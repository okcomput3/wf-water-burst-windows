#include <ctime>
#include <cmath>
#include <random>
#include <vector>

#include <wayfire/output.hpp>
#include <wayfire/opengl.hpp>
#include <wayfire/core.hpp>
#include <wayfire/view-transform.hpp>
#include <wayfire/toplevel-view.hpp>
#include <wayfire/render-manager.hpp>
#include <wayfire/scene-render.hpp>
#include <wayfire/util/duration.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <wayfire/plugins/animate/animate.hpp>

// Vertex shader for fullscreen passes
static const char *water_vert_source = R"(
#version 100
attribute highp vec2 position;
attribute highp vec2 uvPosition;
varying highp vec2 uvpos;
void main() {
    gl_Position = vec4(position.xy, 0.0, 1.0);
    uvpos = uvPosition;
})";

// Vertex shader for drawing individual ripples
static const char *water_ripple_vert_source = R"(
#version 100
attribute highp vec2 position;
attribute highp vec2 uvPosition;
varying highp vec2 uvpos;
uniform mat4 matrix;
void main() {
    gl_Position = matrix * vec4(position.xy * 0.5 + 0.5, 0.0, 1.0);
    uvpos = uvPosition;
})";

// Buffer A - Add colored ripple sources
static const char *water_buffer_a_frag_source = R"(
#version 100
@builtin_ext@
@builtin@
precision highp float;
varying highp vec2 uvpos;
uniform highp float strength;
uniform highp vec2 source_uv_center;
void main() {
    vec2 center = vec2(0.5, 0.5);
    float dist = length(uvpos - center);
    float radius = 0.5;
    float ripple = strength * (1.0 - smoothstep(0.0, radius, dist));
    vec3 color = get_pixel(source_uv_center).rgb;
    gl_FragColor = vec4(color * ripple, ripple);
})";

// Buffer B - Wave propagation
static const char *water_buffer_b_frag_source = R"(
#version 100
precision highp float;
uniform vec2 resolution;
uniform vec4 window_bounds;
uniform sampler2D water_state_texture;
uniform sampler2D original_scene_texture;
uniform float damping_factor;
uniform float boundary_threshold;
uniform float boundary_force_strength;
uniform float color_morph_factor;
uniform float is_hiding;
varying highp vec2 uvpos;
void main() {
    float dx = 1.0 / resolution.x;
    float dy = 1.0 / resolution.y;
    vec4 current = texture2D(water_state_texture, uvpos);
    vec3 color = current.rgb;
    float u = current.a;
    float u_n = texture2D(water_state_texture, vec2(uvpos.x, uvpos.y + dy)).a;
    float u_s = texture2D(water_state_texture, vec2(uvpos.x, uvpos.y - dy)).a;
    float u_e = texture2D(water_state_texture, vec2(uvpos.x + dx, uvpos.y)).a;
    float u_w = texture2D(water_state_texture, vec2(uvpos.x - dx, uvpos.y)).a;
    float laplacian = u_w + u_e + u_s + u_n - 4.0 * u;
    float nu = u + laplacian * 0.5;
    vec2 screen_pos = uvpos * resolution;
    vec2 dist_to_min = screen_pos - window_bounds.xy;
    vec2 dist_to_max = (window_bounds.xy + window_bounds.zw) - screen_pos;
    vec2 force = (1.0 - smoothstep(0.0, boundary_threshold, dist_to_min)) +
                 (1.0 - smoothstep(0.0, boundary_threshold, dist_to_max));
    nu -= (force.x + force.y) * boundary_force_strength;
    vec2 in_window = step(window_bounds.xy, screen_pos) * step(screen_pos, window_bounds.xy + window_bounds.zw);
    float boundary_damp = mix(0.5, 1.0, in_window.x * in_window.y);
    nu *= damping_factor * boundary_damp;
    vec3 original_color = texture2D(original_scene_texture, uvpos).rgb;
    
    // Override colors to exactly match original texture
    if (is_hiding > 0.5) {
        // Closing: transition from texture color to water color
        color = mix(original_color, color, color_morph_factor);
    } else {
        // Opening: force water color to morph exactly back to texture color
        color = original_color;
    }
    
    if (abs(nu) < 0.01) {
        color = original_color;
    }
    gl_FragColor = vec4(color, nu);
})";

// Composite - Apply colored water distortion clipped to window with fade
static const char *water_composite_frag_source = R"(
#version 100
precision highp float;
varying highp vec2 uvpos;
uniform sampler2D scene_texture;
uniform sampler2D water_texture;
uniform vec2 resolution;
uniform float distortion_factor;
uniform vec4 window_bounds;
uniform float window_alpha;
uniform float effect_alpha;
void main() {
    // Check if we're inside the window bounds
    vec2 screen_pos = uvpos * resolution;
    vec2 in_window = step(window_bounds.xy, screen_pos) * 
                     step(screen_pos, window_bounds.xy + window_bounds.zw);

    
    vec2 texel = 1.0 / resolution;
    float h_l = texture2D(water_texture, uvpos - vec2(texel.x, 0.0)).a;
    float h_r = texture2D(water_texture, uvpos + vec2(texel.x, 0.0)).a;
    float h_b = texture2D(water_texture, uvpos - vec2(0.0, texel.y)).a;
    float h_t = texture2D(water_texture, uvpos + vec2(0.0, texel.y)).a;
    vec2 grad = vec2(h_r - h_l, h_t - h_b);
    
    // Fade out distortion effect based on effect_alpha
    vec2 distorted_uv = uvpos + grad * distortion_factor * effect_alpha;
    
    // Sample the scene with distortion
    vec4 scene_color = texture2D(scene_texture, distorted_uv);
    
    // Apply water color effect with fade
  //  vec4 water_data = texture2D(water_texture, uvpos);
   // float water_intensity = abs(water_data.a) * 2.0 * effect_alpha;
    // Use exact water colors without glow multiplier
   // scene_color.rgb = mix(scene_color.rgb, water_data.rgb, clamp(water_intensity, 0.0, 0.8));
    
    // Apply window fade by blending with background
    // When window_alpha is 0, we want to show background (scene without window)
    // When window_alpha is 1, we want to show full window with effects
    scene_color.a = window_alpha;
    
    gl_FragColor = scene_color;
})";


namespace wf
{
namespace helix
{
using namespace wf::scene;
using namespace wf::animate;
using namespace wf::animation;

static const std::string HELIX_TRANSFORMER_NAME = "animation-helix-melt";
wf::option_wrapper_t<wf::animation_description_t> helix_duration{"extra-animations/helix_duration"};
wf::option_wrapper_t<int> helix_block_size{"extra-animations/helix_block_size"};

static const float vertexData[] = { -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f };
static const float coordData[] = { 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };

struct HelixBlock { float x, y, velocity_x, velocity_y, scale; };

class helix_transformer : public wf::scene::view_2d_transformer_t
{
public:
    static constexpr float PARTICLE_TRAVEL_FACTOR = 300.0f;
    static constexpr float RIPPLE_PIXEL_SIZE_START = 0.006f;
    static constexpr float RIPPLE_PIXEL_SIZE_END = 40.0f;
    static constexpr float RIPPLE_STRENGTH = 5.8f;
    static constexpr float BOUNDARY_THRESHOLD = 50.0f;
    static constexpr float BOUNDARY_FORCE = 0.95f;
    static constexpr float DAMPING_FACTOR = 0.99f;
    static constexpr float DISTORTION_FACTOR = 10.5f;

    helix_transformer(wayfire_view view) : wf::scene::view_2d_transformer_t(view)
    {
        this->view = view;
        this->output = view->get_output();
        if (!output) return;

        wf::gles::run_in_context([&] {
            water_buffer_a_prog.compile(water_ripple_vert_source, water_buffer_a_frag_source);
            water_buffer_b_prog.compile(water_vert_source, water_buffer_b_frag_source);
            water_composite_prog.compile(water_vert_source, water_composite_frag_source);
        });

        initialize_blocks(view->get_transformed_node()->get_bounding_box());
        output->render->add_post(&render_post);
    }

    virtual ~helix_transformer()
    {
        if (output) output->render->rem_post(&render_post);
        wf::gles::run_in_context_if_gles([&] {
            water_buffer_a_prog.free_resources();
            water_buffer_b_prog.free_resources();
            water_composite_prog.free_resources();
            water_buffers[0].free();
            water_buffers[1].free();
            original_scene_buffer.free();
        });
    }

    void init_animation(bool hiding)
    {
        is_hiding = hiding;
        if (!hiding) progression.reverse();
        progression.start();
        output->render->schedule_redraw();
    }

    bool is_running() { return progression.running(); }
    void reverse_animation() { progression.reverse(); }
    
    float get_alpha() const
    {
        float eased_progress = 1.0f - std::pow(1.0f - progression.progress(), 3.0);
        return is_hiding ? 1.0f - eased_progress : (1.0f - eased_progress);
    }
    
    wf::geometry_t get_bounding_box() override
    {
        return get_children_bounding_box();
    }

private:
    wayfire_view view;
    wf::output_t *output;

    OpenGL::program_t water_buffer_a_prog, water_buffer_b_prog, water_composite_prog;
    wf::auxilliary_buffer_t water_buffers[2], original_scene_buffer;
    bool is_original_scene_captured = false;
    bool is_hiding = false;

    animation::duration_t progression{helix_duration};
    std::vector<HelixBlock> blocks;

    void initialize_blocks(const wf::geometry_t& bbox)
    {
        std::mt19937 gen(std::time(nullptr));
        std::uniform_real_distribution<float> vel_dist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> scale_dist(0.9f, 1.1f);

        int block_size = helix_block_size;
        if (block_size <= 0) block_size = 20;

        int grid_width = std::max(1, bbox.width / block_size);
        int grid_height = std::max(1, bbox.height / block_size);

        blocks.clear();
        blocks.reserve(grid_width * grid_height);
        for (int row = 0; row < grid_height; ++row) {
            for (int col = 0; col < grid_width; ++col) {
                blocks.emplace_back(HelixBlock{
                    (float)(col * block_size), (float)(row * block_size),
                    vel_dist(gen), vel_dist(gen), scale_dist(gen)
                });
            }
        }
    }

    wf::geometry_t get_current_view_geometry()
    {
        if (auto toplevel = wf::toplevel_cast(view)) return toplevel->get_geometry();
        return view->get_transformed_node()->get_bounding_box();
    }

    void capture_initial_state(const wf::geometry_t& fbg, wf::auxilliary_buffer_t& source)
    {
        if (is_original_scene_captured) return;

        if (original_scene_buffer.allocate(wf::dimensions(fbg)) == wf::buffer_reallocation_result_t::REALLOCATED)
        {
            wf::gles::bind_render_buffer(original_scene_buffer.get_renderbuffer());

            wf::render_target_t rt;
            rt.geometry.x = 0;
            rt.geometry.y = 0;
            rt.geometry.width = fbg.width;
            rt.geometry.height = fbg.height;
            rt.scale = output->handle->scale;

            OpenGL::render_texture(wf::gles_texture_t::from_aux(source), rt, rt.geometry, glm::vec4(1.0f), OpenGL::RENDER_FLAG_CACHED);
        }
        is_original_scene_captured = true;
    }

    void run_simulation_pass(const wf::geometry_t& fbg)
    {
        auto view_geom = get_current_view_geometry();

        wf::gles::bind_render_buffer(water_buffers[1].get_renderbuffer());
        GL_CALL(glViewport(0, 0, fbg.width, fbg.height));

        water_buffer_b_prog.use(wf::TEXTURE_TYPE_RGBA);
        water_buffer_b_prog.uniform2f("resolution", fbg.width, fbg.height);
        water_buffer_b_prog.uniform4f("window_bounds", {view_geom.x, view_geom.y, view_geom.width, view_geom.height});
        water_buffer_b_prog.uniform1f("damping_factor", DAMPING_FACTOR);
        water_buffer_b_prog.uniform1f("boundary_threshold", BOUNDARY_THRESHOLD);
        water_buffer_b_prog.uniform1f("boundary_force_strength", BOUNDARY_FORCE);
        
        // Calculate color morph factor
        float eased_progress = 1.0f - std::pow(1.0f - progression.progress(), 3.0);
        water_buffer_b_prog.uniform1f("color_morph_factor", eased_progress);
        water_buffer_b_prog.uniform1f("is_hiding", is_hiding ? 1.0f : 0.0f);
        
        water_buffer_b_prog.attrib_pointer("position", 2, 0, vertexData);
        water_buffer_b_prog.attrib_pointer("uvPosition", 2, 0, coordData);

        water_buffer_b_prog.uniform1i("water_state_texture", 0);
        water_buffer_b_prog.uniform1i("original_scene_texture", 1);
        GL_CALL(glActiveTexture(GL_TEXTURE0));
        GL_CALL(glBindTexture(GL_TEXTURE_2D, wf::gles_texture_t::from_aux(water_buffers[0]).tex_id));
        GL_CALL(glActiveTexture(GL_TEXTURE1));
        GL_CALL(glBindTexture(GL_TEXTURE_2D, wf::gles_texture_t::from_aux(original_scene_buffer).tex_id));

        GL_CALL(glDisable(GL_BLEND));
        GL_CALL(glDrawArrays(GL_TRIANGLE_FAN, 0, 4));

        std::swap(water_buffers[0], water_buffers[1]);
    }

    void add_ripples_pass(const wf::geometry_t& fbg, wf::gles_texture_t source_tex)
    {
        auto view_geom = get_current_view_geometry();

        wf::gles::bind_render_buffer(water_buffers[0].get_renderbuffer());
        GL_CALL(glEnable(GL_BLEND));
       // GL_CALL(glBlendFunc(GL_ONE, GL_ONE));

        water_buffer_a_prog.use(wf::TEXTURE_TYPE_RGBA);
        water_buffer_a_prog.set_active_texture(source_tex);
        water_buffer_a_prog.attrib_pointer("position", 2, 0, vertexData);
        water_buffer_a_prog.attrib_pointer("uvPosition", 2, 0, coordData);

        glm::mat4 projection = glm::ortho((float)fbg.x, (float)(fbg.x + fbg.width), (float)fbg.y, (float)(fbg.y + fbg.height));

        float eased_progress = 1.0f - std::pow(1.0f - progression.progress(), 3.0);
        float alpha = 1.0f - eased_progress;
        if (alpha <= 0.01f) return;

        int block_size = helix_block_size;

        for (const auto& block : blocks)
        {
            float new_x = block.x + block.velocity_x * eased_progress * PARTICLE_TRAVEL_FACTOR;
            float new_y = block.y + block.velocity_y * eased_progress * PARTICLE_TRAVEL_FACTOR;

            float particle_screen_x = new_x + (block_size / 2.0f) + view_geom.x;
            float particle_screen_y = new_y + (block_size / 2.0f) + view_geom.y;

            float source_u = (block.x + block_size / 2.0f) / view_geom.width;
            float source_v = 1.0f - ((block.y + block_size / 2.0f) / view_geom.height);

            float ripple_pixel_size = RIPPLE_PIXEL_SIZE_START + (1.0f - alpha) * RIPPLE_PIXEL_SIZE_END;

            glm::mat4 model = glm::translate(glm::mat4(1.0f), glm::vec3(particle_screen_x, particle_screen_y, 0.0f));
            model = glm::scale(model, glm::vec3(ripple_pixel_size, ripple_pixel_size, 1.0f));

            water_buffer_a_prog.uniformMatrix4f("matrix", projection * model);
            water_buffer_a_prog.uniform1f("strength", alpha * RIPPLE_STRENGTH);
            water_buffer_a_prog.uniform2f("source_uv_center", std::clamp(source_u, 0.0f, 1.0f), std::clamp(source_v, 0.0f, 1.0f));

            GL_CALL(glDrawArrays(GL_TRIANGLE_FAN, 0, 4));
        }
        water_buffer_a_prog.deactivate();
        GL_CALL(glDisable(GL_BLEND));
    }

    void run_composite_pass(const wf::render_buffer_t& dest, const wf::geometry_t& fbg, wf::gles_texture_t source_tex)
    {
        auto view_geom = get_current_view_geometry();
        
        // Calculate window fade alpha based on animation direction
        // For hiding: start at 1 (visible), end at 0 (invisible)
        // For showing: start at 0 (invisible), end at 1 (visible)
        float eased_progress = 1.0f - std::pow(1.0f - progression.progress(), 3.0);
        float window_alpha = is_hiding ? eased_progress : (1.0f - eased_progress);
        
        // Calculate effect fade alpha
        // For hiding (closing): effect fades out as animation progresses (1.0 -> 0.0)
        // For showing (opening): effect stays strong, then fades out near the end to reveal clean window
        float effect_alpha;
        if (is_hiding) {
            // Closing: effect fades throughout the animation (strong at start, weak at end)
            effect_alpha = 1.0f - eased_progress;
        } else {
            // Opening: progression is REVERSED, so eased_progress goes 1.0 -> 0.0
            // We want effect to fade out only near the END (when eased_progress approaches 0)
            // Effect stays strong until eased_progress drops below 0.4, then fades
            if (eased_progress > 0.4f) {
                effect_alpha = 1.0f;  // Full effect strength
            } else {
                // Fade from 1.0 to 0.0 during the last part (eased_progress 0.4 -> 0.0)
                float fade_progress = eased_progress / 0.4f;  // Normalize to 0-1 range
                effect_alpha = fade_progress;  // Goes from 0.4/0.4=1.0 down to 0.0/0.4=0.0
            }
        }
        
        wf::gles::bind_render_buffer(dest);
        
        // Enable blending for fade effect
        GL_CALL(glEnable(GL_BLEND));
        GL_CALL(glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA));
        
        water_composite_prog.use(wf::TEXTURE_TYPE_RGBA);
        water_composite_prog.attrib_pointer("position", 2, 0, vertexData);
        water_composite_prog.attrib_pointer("uvPosition", 2, 0, coordData);
        water_composite_prog.uniform2f("resolution", fbg.width, fbg.height);
        water_composite_prog.uniform1f("distortion_factor", DISTORTION_FACTOR);
        water_composite_prog.uniform4f("window_bounds", {view_geom.x, view_geom.y, view_geom.width, view_geom.height});
        water_composite_prog.uniform1f("window_alpha", window_alpha);
        water_composite_prog.uniform1f("effect_alpha", effect_alpha);

        water_composite_prog.uniform1i("scene_texture", 0);
        water_composite_prog.uniform1i("water_texture", 1);
        GL_CALL(glActiveTexture(GL_TEXTURE0));
        GL_CALL(glBindTexture(GL_TEXTURE_2D, source_tex.tex_id));
        GL_CALL(glActiveTexture(GL_TEXTURE1));
        GL_CALL(glBindTexture(GL_TEXTURE_2D, wf::gles_texture_t::from_aux(water_buffers[0]).tex_id));

        GL_CALL(glDrawArrays(GL_TRIANGLE_FAN, 0, 4));
        
        GL_CALL(glDisable(GL_BLEND));
    }

    wf::post_hook_t render_post = [this] (wf::auxilliary_buffer_t& source, const wf::render_buffer_t& dest)
    {
        if (!progression.running()) return;

        auto og = output->get_relative_geometry();
        auto fbg = output->render->get_target_framebuffer().framebuffer_box_from_geometry_box(og);

        wf::gles::run_in_context([&] {
            capture_initial_state(fbg, source);

            for (int i = 0; i < 2; i++) {
                if (water_buffers[i].allocate(wf::dimensions(fbg)) == wf::buffer_reallocation_result_t::REALLOCATED) {
                    wf::gles::bind_render_buffer(water_buffers[i].get_renderbuffer());
                    OpenGL::clear({0, 0, 0, 0});
                }
            }

            wf::gles_texture_t source_tex = wf::gles_texture_t::from_aux(source);

            run_simulation_pass(fbg);
            add_ripples_pass(fbg, source_tex);
            run_composite_pass(dest, fbg, source_tex);
        });

        if (progression.running()) {
            output->render->schedule_redraw();
        }
    };
};

class helix_animation : public animation_base_t
{
public:
    void init(wayfire_view view, wf::animation_description_t dur, animation_type type) override
    {
        this->view = view;
        pop_transformer(view);

        auto tmgr = view->get_transformed_node();
        auto node = std::make_shared<helix_transformer>(view);
        tmgr->add_transformer(node, wf::TRANSFORMER_HIGHLEVEL + 1, HELIX_TRANSFORMER_NAME);

        node->init_animation(type & WF_ANIMATE_HIDING_ANIMATION);
    }

    bool step() override
    {
        if (!view || !view->get_transformed_node()) return false;
        auto tr = get_transformer();
        if (tr && !tr->is_running()) {
            pop_transformer(view);
            return false;
        }
        return tr != nullptr;
    }

    void reverse() override
    {
        if (auto tr = get_transformer()) tr->reverse_animation();
    }

    void cancel()
    {
        pop_transformer(view);
    }
private:
    wayfire_view view;

    std::shared_ptr<helix_transformer> get_transformer() {
        if (view && view->get_transformed_node()) {
            return view->get_transformed_node()->get_transformer<helix_transformer>(HELIX_TRANSFORMER_NAME);
        }
        return nullptr;
    }

    void pop_transformer(wayfire_view v) {
        if (v && v->get_transformed_node() && v->get_transformed_node()->get_transformer(HELIX_TRANSFORMER_NAME)) {
            v->get_transformed_node()->rem_transformer(HELIX_TRANSFORMER_NAME);
        }
    }
};

} // namespace helix
} // namespace wf
//amazing
