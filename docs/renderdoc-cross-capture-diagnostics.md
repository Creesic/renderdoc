Highest Priority
1. diff_shader_invocations
- Compare two vertex or pixel traces across captures.
- Align inputs, constants, instructions, temporaries, and outputs.
- Report the first divergent instruction automatically.
- This would have replaced our full-trace extraction and custom Python replay.

Implemented in `renderdoc-mcp`: `diff_shader_invocations` accepts a capture/event/invocation pair
for each run and supports vertex or pixel traces. It compares named inputs and typed constant
blocks, aligns executed instructions by normalized disassembly (falling back to execution order),
compares post-instruction temporary/register changes, and compares reflected semantic outputs.
Float absolute/relative tolerances and response caps are configurable. The response reports both
pre-execution differences and `first_divergence`, including the instruction/disassembly and first
changed register values. Trace truncation is explicit rather than silently treating a capped trace
as complete.
2. decode_post_vs_outputs
- Expose Mesh Viewer’s post-VS data as typed semantics.
- Return POSITION, COLOR0, COLOR1, texture coordinates, etc. for selected vertices or all vertices.
- This would directly verify that packed 0x4D000424 becomes the expected GPU-side COLOR1.
3. trace_pixel_provenance
- Start from a final pixel and walk backward through draws, copies, resolves, and intermediate render targets.
- For each producer, include interpolants, shader output, blend result, and sampled source pixels.
- This is the most useful next tool for the current over-bright body: it could identify exactly where the correct body alpha first becomes wrong.
Strong Follow-Ups
4. Content-aware cross-capture draw matching
- Extend diff_draw_sequences beyond topology and attachment counts.
- Fingerprint shader bytecode, vertex/index data, texture dimensions/content, constants, render target, and post-VS positions.
- Return ranked corresponding draws with confidence scores.
- This prevents comparing different body passes or different car rotations.
5. Cross-capture constant-buffer diff
- Typed field and matrix comparison rather than raw bytes.
- Search a sequence for the draw whose transform constants most closely match another capture.
- It would have found the Plume frame nearest xemu’s c139 automatically.
6. Interpolant provenance
- Given a pixel, report its primitive, barycentrics, three post-VS vertex values, and resulting PS interpolant.
- This bridges the current gap between “vertex output is correct” and “pixel shader received the correct COLOR1.”
7. Texture threshold analysis
- Channel histograms and masks around thresholds such as alpha <0.25, 0.25-0.75, and >0.75.
- Compare before/after a draw and across captures.
- Especially useful for MM3’s classification/tag render targets.
The ideal workflow would become three calls:
find_corresponding_draw
→ diff_shader_invocations(stage=vertex)
→ trace_pixel_provenance(channel=alpha)
That would reduce this investigation from several manual runs to locating the first divergent GPU operation directly.