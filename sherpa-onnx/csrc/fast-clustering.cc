// sherpa-onnx/csrc/fast-clustering.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/fast-clustering.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

#include "Eigen/Dense"
#if defined(_MSC_VER)
// The vendored fastcluster sources use "#pragma STDC", which MSVC does
// not know (warning C4068).
#pragma warning(push)
#pragma warning(disable : 4068)
#endif
#include "fastcluster-all-in-one.h"  // NOLINT
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace sherpa_onnx {

namespace {

using RowMajorMatrixXf =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMajorMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

void ComputeCondensedCosineDistances(
    const Eigen::Ref<const RowMajorMatrixXf> &m, double *distance) {
  const int32_t num_rows = static_cast<int32_t>(m.rows());
  constexpr int32_t kGemmThreshold = 128;
  constexpr int32_t kBlockRows = 64;

  size_t k = 0;
  if (num_rows < kGemmThreshold) {
    for (int32_t i = 0; i != num_rows; ++i) {
      auto v = m.row(i);
      for (int32_t j = i + 1; j != num_rows; ++j) {
        double cosine_similarity = v.dot(m.row(j));
        double cosine_dissimilarity = 1.0 - cosine_similarity;

        if (cosine_dissimilarity < 0.0) {
          cosine_dissimilarity = 0.0;
        }

        distance[k] = cosine_dissimilarity;
        ++k;
      }
    }
    return;
  }

  RowMajorMatrixXf strip(std::min(kBlockRows, num_rows), num_rows);
  for (int32_t bi = 0; bi < num_rows; bi += kBlockRows) {
    int32_t rows_i = std::min(kBlockRows, num_rows - bi);
    int32_t tail_cols = num_rows - bi;

    strip.topLeftCorner(rows_i, tail_cols).noalias() =
        m.middleRows(bi, rows_i) * m.bottomRows(tail_cols).transpose();

    for (int32_t r = 0; r != rows_i; ++r) {
      const float *row_ptr = strip.row(r).data();
      for (int32_t c = r + 1; c != tail_cols; ++c) {
        double cosine_dissimilarity = 1.0 - static_cast<double>(row_ptr[c]);
        if (cosine_dissimilarity < 0.0) {
          cosine_dissimilarity = 0.0;
        }

        distance[k] = cosine_dissimilarity;
        ++k;
      }
    }
  }
}

}  // namespace

class FastClustering::Impl {
 public:
  explicit Impl(const FastClusteringConfig &config) : config_(config) {}

  std::vector<int32_t> Cluster(float *features, int32_t num_rows,
                               int32_t num_cols,
                               std::vector<float> *silhouettes) const {
    if (silhouettes) {
      silhouettes->clear();
    }

    if (num_rows <= 0) {
      return {};
    }

    if (num_rows == 1) {
      if (silhouettes) {
        silhouettes->assign(1, 0.0f);
      }
      return {0};
    }

    Eigen::Map<RowMajorMatrixXf> m(features, num_rows, num_cols);
    m.rowwise().normalize();

    const size_t num_pairs =
        (static_cast<size_t>(num_rows) * static_cast<size_t>(num_rows - 1)) / 2;
    std::unique_ptr<double[]> distance(new double[num_pairs]);
    ComputeCondensedCosineDistances(m, distance.get());

    std::vector<int32_t> merge(static_cast<size_t>(2) *
                               static_cast<size_t>(num_rows - 1));
    std::vector<double> height(static_cast<size_t>(num_rows - 1));

    fastclustercpp::hclust_fast(num_rows, distance.get(),
                                fastclustercpp::HCLUST_METHOD_COMPLETE,
                                merge.data(), height.data());

    std::vector<int32_t> labels(num_rows);
    if (config_.num_clusters > 0) {
      // cutree_k() puts every point into cluster 0 if it is asked for more
      // clusters than there are points
      int32_t num_clusters = std::min(config_.num_clusters, num_rows);

      fastclustercpp::cutree_k(num_rows, merge.data(), num_clusters,
                               labels.data());
    } else {
      fastclustercpp::cutree_cdist(num_rows, merge.data(), height.data(),
                                   config_.threshold, labels.data());
    }

    if (silhouettes) {
      ComputeSilhouettes(m, labels, silhouettes);
    }

    return labels;
  }

 private:
  // Compute per-point silhouette coefficients directly from the unit-normalized
  // embeddings using cluster means: for each cluster C,
  //   mean_{j in C} (1 - <x_i, x_j>) = 1 - <x_i, mean(C)>.
  // This avoids both reading the distance array mutated in place by
  // hclust_fast() and allocating a second O(N^2) copy of the distance matrix.
  static void ComputeSilhouettes(const Eigen::Ref<const RowMajorMatrixXf> &m,
                                 const std::vector<int32_t> &labels,
                                 std::vector<float> *silhouettes) {
    assert(silhouettes && "silhouettes output pointer must not be null");
    assert(!labels.empty() && "labels must not be empty");

    const int32_t num_rows = static_cast<int32_t>(m.rows());
    const int32_t num_cols = static_cast<int32_t>(m.cols());
    const int32_t num_clusters =
        *std::max_element(labels.begin(), labels.end()) + 1;
    assert(num_clusters > 0 && "labels must contain non-negative cluster ids");

    std::vector<int32_t> counts(num_clusters, 0);
    for (int32_t i = 0; i != num_rows; ++i) {
      counts[labels[i]] += 1;
    }

    int32_t non_empty_clusters = 0;
    bool any_non_singleton = false;
    for (int32_t c = 0; c != num_clusters; ++c) {
      if (counts[c] > 0) {
        non_empty_clusters += 1;
        if (counts[c] > 1) {
          any_non_singleton = true;
        }
      }
    }

    if (!any_non_singleton) {
      silhouettes->assign(num_rows, 0.0f);
      return;
    }

    if (non_empty_clusters == 1) {
      silhouettes->assign(num_rows, kSilhouetteUnavailable);
      return;
    }

    RowMajorMatrixXd sums = RowMajorMatrixXd::Zero(num_clusters, num_cols);
    for (int32_t i = 0; i != num_rows; ++i) {
      const float *src = m.row(i).data();
      double *dst = sums.row(labels[i]).data();
      for (int32_t d = 0; d != num_cols; ++d) {
        dst[d] += static_cast<double>(src[d]);
      }
    }

    RowMajorMatrixXf means = RowMajorMatrixXf::Zero(num_clusters, num_cols);
    for (int32_t c = 0; c != num_clusters; ++c) {
      if (counts[c] > 0) {
        double inv_count = 1.0 / counts[c];
        const double *src = sums.row(c).data();
        float *dst = means.row(c).data();
        for (int32_t d = 0; d != num_cols; ++d) {
          dst[d] = static_cast<float>(src[d] * inv_count);
        }
      }
    }

    const bool use_gemm_dots = (num_rows >= 128 && num_clusters >= 16);
    RowMajorMatrixXf mean_dots;
    if (use_gemm_dots) {
      mean_dots.resize(num_rows, num_clusters);
      mean_dots.noalias() = m * means.transpose();
    }

    silhouettes->assign(num_rows, 0.0f);
    for (int32_t row_index = 0; row_index != num_rows; ++row_index) {
      int32_t row_point_cluster = labels[row_index];
      int32_t own_other = counts[row_point_cluster] - 1;
      if (own_other <= 0) {
        // For singleton clusters, the coefficient is 0.0.
        continue;
      }

      auto row_vec = m.row(row_index);
      auto get_mean_dot = [&](int32_t c) -> double {
        if (use_gemm_dots) {
          return static_cast<double>(mean_dots(row_index, c));
        }
        return static_cast<double>(row_vec.dot(means.row(c)));
      };

      double self_dot = static_cast<double>(row_vec.squaredNorm());
      double own_sum_dot =
          get_mean_dot(row_point_cluster) * counts[row_point_cluster] -
          self_dot;
      double a = 1.0 - own_sum_dot / own_other;
      if (a < 0.0) {
        a = 0.0;
      }

      double b = std::numeric_limits<double>::infinity();
      for (int32_t cluster_index = 0; cluster_index != num_clusters;
           ++cluster_index) {
        if (cluster_index == row_point_cluster || counts[cluster_index] == 0) {
          continue;
        }

        double mean = 1.0 - get_mean_dot(cluster_index);
        if (mean < 0.0) {
          mean = 0.0;
        }

        if (mean < b) {
          b = mean;
        }
      }

      double denom = std::max(a, b);
      (*silhouettes)[row_index] =
          denom > 0.0 ? static_cast<float>((b - a) / denom) : 0.0f;
    }
  }

  FastClusteringConfig config_;
};

FastClustering::FastClustering(const FastClusteringConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

FastClustering::~FastClustering() = default;

std::vector<int32_t> FastClustering::Cluster(
    float *features, int32_t num_rows, int32_t num_cols,
    std::vector<float> *silhouettes /*= nullptr*/) const {
  return impl_->Cluster(features, num_rows, num_cols, silhouettes);
}
}  // namespace sherpa_onnx
