# Third-party notices

PPOStudio includes or is built with the following third-party software. Each component
remains under its own license. The full license texts are installed in
`share/doc/PPOStudio/third_party/<component>/` (from the pinned sources of
`cmake/Dependencies.cmake`) and are reproduced or referenced below.

| Component | Version | License | Where it is used |
|---|---|---|---|
| [nlohmann/json](https://github.com/nlohmann/json) | 3.12.0 | MIT | every program and library; headers installed with the SDK |
| [libsodium](https://github.com/jedisct1/libsodium) | 1.0.22 | ISC | ppokit-run, ppokit-worker (linked statically): what two computers say to each other |
| [rl_tools](https://github.com/rl-tools/rl-tools) | 63a7520 | MIT | the tests of PPOStudio only; not installed |
| [Dear ImGui](https://github.com/ocornut/imgui) | 1.92.1-docking | MIT | ppokit-studio |
| [ImPlot](https://github.com/epezent/implot) | 0.17 | MIT | ppokit-studio |
| [imnodes](https://github.com/Nelarius/imnodes) | 2d0c280 | MIT | ppokit-studio |
| [raylib](https://github.com/raysan5/raylib) | 5.5 | zlib | ppokit-studio, ppokit-viewer (linked statically) |
| [rlImGui](https://github.com/raylib-extras/rlImGui) | 4d8a618 | zlib | ppokit-studio |
| [GLFW](https://github.com/glfw/glfw) (bundled in raylib) | raylib 5.5 copy | zlib | ppokit-studio, ppokit-viewer |

The Release packages for Windows also hold the runtime of Microsoft Visual C++ (`msvcp140*.dll`, `vcruntime140*.dll`,
`concrt140.dll`, beside the programs), redistributed under the licence terms of Microsoft Visual Studio.

### Libraries bundled in raylib 5.5 and Dear ImGui

raylib compiles single-file libraries of its `src/external` folder into its modules. The table
lists those that ppokit-studio and ppokit-viewer contain (checked on the symbols of the Linux
programs; raylib's audio module, with miniaudio, dr_libs, stb_vorbis, jar_xm, jar_mod and qoa,
is not linked). Dear ImGui bundles its own copies of three stb libraries.

| Component | License | Copyright | Where it is used |
|---|---|---|---|
| GLFW (raylib's copy, see above) | zlib | Marcus Geelnard, Camilla Löwy | ppokit-studio, ppokit-viewer |
| glad (generated OpenGL loader) | MIT (glad); Apache-2.0 (Khronos specification) | David Herberth; The Khronos Group Inc. | ppokit-studio, ppokit-viewer |
| stb_image, stb_image_write, stb_image_resize2, stb_perlin, stb_truetype, stb_rect_pack | MIT or public domain (choice) | Sean Barrett | ppokit-studio, ppokit-viewer |
| stb_truetype, stb_rect_pack, stb_textedit (Dear ImGui's imstb_* copies) | MIT or public domain (choice) | Sean Barrett | ppokit-studio |
| msf_gif | MIT or public domain (choice) | Miles Fogle | ppokit-studio, ppokit-viewer |
| sinfl, sdefl | MIT or public domain (choice) | Micha Mettke | ppokit-studio, ppokit-viewer |
| qoi | MIT | Dominic Szablewski | ppokit-studio, ppokit-viewer |
| rprand, rl_gputex | zlib | Ramon Santamaria | ppokit-studio, ppokit-viewer |
| dirent (Windows only) | permissive notice below | Kevlin Henney | ppokit-studio, ppokit-viewer |
| cgltf (with jsmn) | MIT | Johannes Kuhlmann; Serge A. Zaitsev | ppokit-viewer |
| tinyobj_loader_c | MIT | Syoyo Fujita and many contributors | ppokit-viewer |
| par_shapes | MIT | Philip Rideout | ppokit-viewer |
| vox_loader | MIT | Johann Nadalutti | ppokit-viewer |
| m3d | MIT | bzt (bztsrc@gitlab) | ppokit-viewer |

The libraries offered under "MIT or public domain" are used under the MIT License. Each one
keeps its full notice at the top or at the end of its file in the raylib 5.5 sources
(https://github.com/raysan5/raylib/tree/5.5/src/external) and in Dear ImGui 1.92.1.

## nlohmann/json — MIT

Copyright (c) 2013-2025 Niels Lohmann

## rl_tools — MIT

Copyright (c) 2023 Jonas Eschmann

## Dear ImGui — MIT

Copyright (c) 2014-2025 Omar Cornut

## ImPlot — MIT

Copyright (c) 2020 Evan Pezent

## imnodes — MIT

Copyright (c) 2019 Johann Muszynski

## Libraries bundled in raylib and Dear ImGui — MIT

- glad: Copyright (c) 2013-2022 David Herberth
- stb_image, stb_image_write, stb_image_resize2, stb_perlin, stb_truetype, stb_rect_pack,
  stb_textedit: Copyright (c) 2017 Sean Barrett
- msf_gif: Copyright (c) 2021 Miles Fogle
- sinfl, sdefl: Copyright (c) 2020-2023 Micha Mettke
- qoi: Copyright (c) 2021, Dominic Szablewski - https://phoboslab.org
- cgltf: Copyright (c) 2018-2021 Johannes Kuhlmann
- jsmn (inside cgltf): Copyright (c) 2010 Serge A. Zaitsev
- tinyobj_loader_c: Copyright (c) 2016 - 2019 Syoyo Fujita and many contributors
- par_shapes: Copyright (c) 2019 Philip Rideout
- vox_loader: Copyright (c) 2021 Johann Nadalutti
- m3d: Copyright (C) 2020 bzt (bztsrc@gitlab)

The MIT License, as it applies to the components of this section and to the five above:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this
> software and associated documentation files (the "Software"), to deal in the Software
> without restriction, including without limitation the rights to use, copy, modify, merge,
> publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
> to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
> INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
> PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
> FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
> DEALINGS IN THE SOFTWARE.

## raylib — zlib

Copyright (c) 2013-2024 Ramon Santamaria (@raysan5)

## rlImGui — zlib

Copyright (c) 2020-2021 Jeffery Myers

## GLFW — zlib

Copyright (c) 2002-2006 Marcus Geelnard
Copyright (c) 2006-2019 Camilla Löwy

## rprand, rl_gputex (bundled in raylib) — zlib

Copyright (c) 2023 Ramon Santamaria (@raysan5) (rprand)
Copyright (c) 2013-2022 Ramon Santamaria (@raysan5) (rl_gputex)

The zlib License, as it applies to the five components above:

> This software is provided 'as-is', without any express or implied warranty. In no event
> will the authors be held liable for any damages arising from the use of this software.
>
> Permission is granted to anyone to use this software for any purpose, including
> commercial applications, and to alter it and redistribute it freely, subject to the
> following restrictions:
>
> 1. The origin of this software must not be misrepresented; you must not claim that you
>    wrote the original software. If you use this software in a product, an acknowledgment
>    in the product documentation would be appreciated but is not required.
> 2. Altered source versions must be plainly marked as such, and must not be misrepresented
>    as being the original software.
> 3. This notice may not be removed or altered from any source distribution.

## libsodium — ISC

Copyright (c) 2013-2026 Frank Denis <j at pureftpd dot org>

> Permission to use, copy, modify, and/or distribute this software for any purpose with or
> without fee is hereby granted, provided that the above copyright notice and this permission
> notice appear in all copies.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
> SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL
> THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY
> DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF
> CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE
> OR PERFORMANCE OF THIS SOFTWARE.

## OpenGL specification (glad) — Apache-2.0

Copyright (c) 2013-2020 The Khronos Group Inc.

The OpenGL loader that glad generated for raylib is derived from the Khronos OpenGL
specification, licensed under the Apache License, Version 2.0. Its full text is installed in
`share/doc/PPOStudio/third_party/Khronos/LICENSE-2.0.txt`.

## dirent (bundled in raylib, Windows only)

> Copyright Kevlin Henney, 1997, 2003. All rights reserved.
>
> Permission to use, copy, modify, and distribute this software and its documentation for any
> purpose is hereby granted without fee, provided that this copyright and permissions notice
> appear in all copies and derivatives.
>
> This software is supplied "as is" without express or implied warranty.

## dm_control: the robot of examples/walker — Apache-2.0

Copyright The dm_control Authors

`examples/walker/walker.xml` and `examples/walker/common/` come from
[dm_control](https://github.com/google-deepmind/dm_control), licensed under the Apache License, Version 2.0; the left
leg was painted blue. The full text is in `examples/walker/LICENSE-dm_control`. MuJoCo and GLFW are not part of
PPOStudio: the example downloads them when someone builds it.
