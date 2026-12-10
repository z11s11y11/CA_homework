#pragma once

// Compile-time geometry of the v9 kernel.  Every field can be overridden with
// -DV9_*; the defaults below are the configuration selected by the sweep in
// v9/README.md.

#ifndef V9_CTA_M
#define V9_CTA_M 192
#endif
#ifndef V9_CTA_N
#define V9_CTA_N 192
#endif
#ifndef V9_CTA_K
#define V9_CTA_K 16
#endif
#ifndef V9_WARPS_M
#define V9_WARPS_M 2
#endif
#ifndef V9_WARPS_N
#define V9_WARPS_N 2
#endif
#ifndef V9_STAGES
#define V9_STAGES 4
#endif
#ifndef V9_RASTER_GROUP
#define V9_RASTER_GROUP 6
#endif
#ifndef V9_RASTER_ORDER
#define V9_RASTER_ORDER 1
#endif
#ifndef V9_MIN_BLOCKS
#define V9_MIN_BLOCKS 2
#endif
#ifndef V9_FRAG_BUFFERS
#define V9_FRAG_BUFFERS 1
#endif
