#version 450
layout(location = 1) flat in uint v_kind;
layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 0) uniform ImmediateData {
    vec4 tint;
} u_immediate_data;

void main()
{
    o_color = vec4(u_immediate_data.tint.rgb * (0.9 + 0.1 * float(v_kind)), u_immediate_data.tint.a);
}
