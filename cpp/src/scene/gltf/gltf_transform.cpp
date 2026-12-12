// A glTF node tree's 4 x 4 matrices: product, translation-rotation-scale, the point and the normal moved.
#include "bolt/scene/gltf.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/image.hpp"
#include "bolt/scene/lamp_rules.hpp"
#include "bolt/scene/material_rules.hpp"
#include "bolt/scene/scenes.hpp"
#include "gltf_document.hpp"
#include "gltf_loader.hpp"

namespace bolt {

    using namespace gltf_detail;

    namespace gltf_detail {

        Mat identity() {
            Mat m{};
            m[0] = m[5] = m[10] = m[15] = 1.0;
            return m;
        }

        Mat multiply(const Mat& a, const Mat& b) {
            Mat r{};
            for (int c = 0; c < 4; ++c) {
                for (int row = 0; row < 4; ++row) {
                    Real s = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        s += a[4 * k + row] * b[4 * c + k];
                    }
                    r[4 * c + row] = s;
                }
            }
            return r;
        }

        // T R S of a node's translation, rotation (the quaternion x y z w) and scale.
        Mat from_trs(Vec3 t, std::array<Real, 4> q, Vec3 s) {
            const Real n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            const Real x = q[0] / n, y = q[1] / n, z = q[2] / n, w = q[3] / n;
            const Real r[3][3] = {{Real(1.0 - 2.0 * (y * y + z * z)), Real(2.0 * (x * y - z * w)),
                                   Real(2.0 * (x * z + y * w))},
                                  {Real(2.0 * (x * y + z * w)), Real(1.0 - 2.0 * (x * x + z * z)),
                                   Real(2.0 * (y * z - x * w))},
                                  {Real(2.0 * (x * z - y * w)), Real(2.0 * (y * z + x * w)),
                                   Real(1.0 - 2.0 * (x * x + y * y))}};
            const Real scale[3] = {s.x, s.y, s.z};
            Mat m = identity();
            for (int c = 0; c < 3; ++c) {
                for (int row = 0; row < 3; ++row) {
                    m[4 * c + row] = r[row][c] * scale[c];
                }
            }
            m[12] = t.x;
            m[13] = t.y;
            m[14] = t.z;
            return m;
        }

        Vec3 column(const Mat& m, int c) {
            return {m[4 * c], m[4 * c + 1], m[4 * c + 2]};
        }

        Vec3 transform_point(const Mat& m, Vec3 p) {
            return p.x * column(m, 0) + p.y * column(m, 1) + p.z * column(m, 2) +
                   column(m, 3);
        }

        // The determinant of the matrix's upper 3 x 3.
        Real determinant(const Mat& m) {
            return dot(column(m, 0), cross(column(m, 1), column(m, 2)));
        }

        // A normal by the inverse transpose of the upper 3 x 3, unit length.
        Vec3 transform_normal(const Mat& m, Vec3 n) {
            const Vec3 c0 = column(m, 0), c1 = column(m, 1), c2 = column(m, 2);
            const Vec3 v = n.x * cross(c1, c2) + n.y * cross(c2, c0) + n.z * cross(c0, c1);
            return normalize(determinant(m) < 0.0 ? -v : v);
        }

    }  // namespace gltf_detail

}  // namespace bolt
