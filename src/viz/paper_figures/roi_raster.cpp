// Orthographic, back-face culled z-buffer for Figure 8a.
// The depth-only pass estimates ambient occlusion on the original surface.
// The colour pass interpolates normals and binary region membership, not RGB.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

using Vec = std::array<double, 3>;

static double dot(Vec a, Vec b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static Vec unit(Vec a) {
    double k = 1.0 / std::sqrt(std::max(1e-20, dot(a, a)));
    return {k*a[0], k*a[1], k*a[2]};
}

// Screen y increases downwards, z towards the camera. Each row of attributes
// is normal.xyz, ambient visibility, Early weight and Lateral weight.
extern "C" void raster(const double *pos, const int32_t *faces, int n,
                       int width, int height, float *depth,
                       const double *attributes, uint8_t *pixels) {
    const Vec light = unit({-.24, .54, .84});
    const Vec half = unit({light[0], light[1], light[2]+1.});
    const Vec palette[] = {{233,234,236}, {94,157,195}, {245,166,76}};
    std::fill(depth, depth + width*height, -1e8f);
    for (int f = 0; f < n; ++f) {
        int i = faces[3*f], j = faces[3*f+1], k = faces[3*f+2];
        auto p = pos + 3*i, q = pos + 3*j, r = pos + 3*k;
        double ax = q[0]-p[0], ay = q[1]-p[1], bx = r[0]-p[0], by = r[1]-p[1];
        double det = ax*by - ay*bx;
        if (det >= -1e-10) continue;
        int x0 = std::max(0, int(std::ceil(std::min({p[0], q[0], r[0]}))));
        int x1 = std::min(width-1, int(std::floor(std::max({p[0], q[0], r[0]}))));
        int y0 = std::max(0, int(std::ceil(std::min({p[1], q[1], r[1]}))));
        int y1 = std::min(height-1, int(std::floor(std::max({p[1], q[1], r[1]}))));
        ax /= det; ay /= det; bx /= det; by /= det;
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                double b = (x-p[0])*by - (y-p[1])*bx;
                double c = ax*(y-p[1]) - ay*(x-p[0]);
                double a = 1-b-c;
                if (std::min({a,b,c}) < -1e-8) continue;
                int index = y*width+x;
                double z = a*p[2] + b*q[2] + c*r[2];
                if (z <= depth[index]) continue;
                depth[index] = float(z);
                if (!attributes) continue;
                double v[6];
                for (int l = 0; l < 6; ++l) {
                    v[l] = a*attributes[6*i+l] + b*attributes[6*j+l] + c*attributes[6*k+l];
                }
                Vec normal = unit({v[0], v[1], v[2]});
                int roi = (v[4] >= .5) ? 1 : ((v[5] >= .5) ? 2 : 0);
                double vis = std::clamp(v[3], 0., 1.);
                double key = std::max(dot(normal, light), 0.);
                double shade = .59 + .21*key + .10*std::max(normal[2], 0.) + .16*vis;
                shade *= .81 + .19*vis;
                double gloss = 5*std::pow(std::max(0., dot(normal, half)), 19.)*vis;
                if (roi) shade = 1. + .68*(shade-.954);
                auto out = pixels + 4*index;
                for (int l = 0; l < 3; ++l) {
                    double channel = palette[roi][l]*shade + gloss;
                    out[l] = uint8_t(std::clamp(std::round(channel), 0., 255.));
                }
                out[3] = 255;
            }
        }
    }
}
