// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// include/strata/laminae/laminae.hpp - the Laminae layer's common header.
//
// The layer holds everything this fork adds to the engine.  An upstream source carries only a hook: a short
// `#if STRATA_LAMINAE` block that calls into strata::laminae and otherwise preprocesses away, so a build with
// -DSTRATA_LAMINAE=OFF compiles the upstream translation unit character for character and links none of the
// layer's objects.  Two rules keep that true:
//
//   - A hook never changes an upstream line.  Where the layer has to alter one, the `#if` carries an `#else`
//     holding the upstream text verbatim, so the OFF preprocessor output still matches upstream.
//   - A hook never needs a new upstream declaration beyond its own.  Where the layer needs engine state, it
//     adds a MEMBER FUNCTION to the engine class (declared in the upstream header inside `#if STRATA_LAMINAE`,
//     defined in a layer translation unit): a member function may be defined in any translation unit, so the
//     body lives in the layer while the hook stays one call.
//
// The layer is built for the CUDA / HIP engine only.  The Metal and SYCL builds are separate CMake projects
// that do not define STRATA_LAMINAE.
#pragma once

namespace strata::laminae {}
