#version 450

layout(location = 0) in vec3 frag_world_position;
layout(location = 1) in vec3 frag_normal;
layout(location = 2) in vec2 frag_uv;
layout(location = 3) in vec4 frag_light_clip; // позиция точки в пространстве "солнца"

layout(set = 0, binding = 0, std140) uniform SceneData {
    mat4 view_proj;
    vec4 camera_position;
    vec4 ambient;
    vec4 dir_direction;
    vec4 dir_color;
    mat4 light_view_proj;
    vec4 shadow_params;
} scene;

layout(set = 0, binding = 1) uniform sampler2DShadow shadow_map;

layout(set = 1, binding = 0, std140) uniform ModelData {
    mat4 model;
    mat4 normal_matrix;
    vec4 albedo;
    vec4 specular;
} object;

layout(set = 1, binding = 1) uniform sampler2D albedo_texture;

layout(location = 0) out vec4 out_color;

float shadowFactor(vec4 light_clip, float n_dot_l) {
    if (scene.shadow_params.y < 0.5) {
        return 1.0;
    }

    // Перспективное деление
    vec3 ndc = light_clip.xyz / light_clip.w;

    vec2 uv = ndc.xy * 0.5 + 0.5;

    // За пределами карты теней тени нет.
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
        return 1.0;
    }

    float bias = max(scene.shadow_params.x * (1.0 - n_dot_l), scene.shadow_params.x * 0.25);

    return texture(shadow_map, vec3(uv, ndc.z - bias));
}

void main() {
    vec3 N = normalize(frag_normal);
    vec3 V = normalize(scene.camera_position.xyz - frag_world_position);
    vec3 L = normalize(-scene.dir_direction.xyz);
    vec3 light = scene.dir_color.rgb * scene.dir_color.w;

    // Альбедо из текстуры, умноженное на оттенок из интерфейса
    vec3 albedo = texture(albedo_texture, frag_uv).rgb * object.albedo.rgb;

    // Рассеянный свет: тень на него не влияет
    vec3 ambient = scene.ambient.rgb * scene.ambient.w * albedo;

    // Диффузная составляющая
    float n_dot_l = max(dot(N, L), 0.0);
    vec3 diffuse = light * albedo * n_dot_l;

    // Зеркальная составляющая
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), object.specular.w);
    vec3 specular = light * object.specular.rgb * (n_dot_l > 0.0 ? spec : 0.0);

    // тень ослабляет только свет от солнца
    float shadow = shadowFactor(frag_light_clip, n_dot_l);

    out_color = vec4(ambient + (diffuse + specular) * shadow, 1.0);
}