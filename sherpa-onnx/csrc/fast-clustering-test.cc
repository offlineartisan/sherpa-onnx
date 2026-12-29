// sherpa-onnx/csrc/fast-clustering-test.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/fast-clustering.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

namespace {

std::vector<float> MakeDeterministicEmbeddings(int32_t num_rows,
                                               int32_t num_cols,
                                               int32_t num_groups,
                                               uint32_t seed) {
  std::vector<float> features(static_cast<size_t>(num_rows) * num_cols);
  uint32_t state = seed;
  auto next_unit = [&state]() -> float {
    state = state * 1664525u + 1013904223u;
    // Map top 24 bits to [-1, 1]
    return (static_cast<float>(state >> 8) / 8388608.0f) - 1.0f;
  };

  for (int32_t i = 0; i != num_rows; ++i) {
    for (int32_t d = 0; d != num_cols; ++d) {
      features[static_cast<size_t>(i) * num_cols + d] = next_unit();
    }

    features[static_cast<size_t>(i) * num_cols + (i % num_groups)] += 2.0f;
  }

  return features;
}

std::vector<float> ComputeReferenceSilhouettes(
    const std::vector<float> &raw_features, int32_t num_rows, int32_t num_cols,
    const std::vector<int32_t> &labels) {
  std::vector<double> norm(static_cast<size_t>(num_rows) * num_cols, 0.0);
  for (int32_t i = 0; i != num_rows; ++i) {
    double sq = 0.0;
    for (int32_t d = 0; d != num_cols; ++d) {
      size_t idx = static_cast<size_t>(i) * num_cols + d;
      double v = static_cast<double>(raw_features[idx]);
      sq += v * v;
    }

    double inv = sq > 0.0 ? 1.0 / std::sqrt(sq) : 0.0;
    for (int32_t d = 0; d != num_cols; ++d) {
      size_t idx = static_cast<size_t>(i) * num_cols + d;
      norm[idx] = static_cast<double>(raw_features[idx]) * inv;
    }
  }

  int32_t num_clusters = *std::max_element(labels.begin(), labels.end()) + 1;
  std::vector<double> sum(static_cast<size_t>(num_rows) * num_clusters, 0.0);
  std::vector<int32_t> count(static_cast<size_t>(num_rows) * num_clusters, 0);

  for (int32_t i = 0; i != num_rows; ++i) {
    for (int32_t j = i + 1; j != num_rows; ++j) {
      double dot = 0.0;
      for (int32_t d = 0; d != num_cols; ++d) {
        dot += norm[static_cast<size_t>(i) * num_cols + d] *
               norm[static_cast<size_t>(j) * num_cols + d];
      }

      double dist = 1.0 - dot;
      if (dist < 0.0) {
        dist = 0.0;
      }

      sum[static_cast<size_t>(i) * num_clusters + labels[j]] += dist;
      count[static_cast<size_t>(i) * num_clusters + labels[j]] += 1;

      sum[static_cast<size_t>(j) * num_clusters + labels[i]] += dist;
      count[static_cast<size_t>(j) * num_clusters + labels[i]] += 1;
    }
  }

  std::vector<float> silhouettes(num_rows, 0.0f);
  for (int32_t i = 0; i != num_rows; ++i) {
    int32_t c = labels[i];
    size_t base = static_cast<size_t>(i) * num_clusters;
    if (count[base + c] == 0) {
      continue;
    }

    double a = sum[base + c] / count[base + c];
    double b = std::numeric_limits<double>::infinity();
    for (int32_t k = 0; k != num_clusters; ++k) {
      if (k == c || count[base + k] == 0) {
        continue;
      }

      double mean = sum[base + k] / count[base + k];
      if (mean < b) {
        b = mean;
      }
    }

    if (!std::isfinite(b)) {
      silhouettes[i] = kSilhouetteUnavailable;
      continue;
    }

    double denom = std::max(a, b);
    silhouettes[i] = denom > 0.0 ? static_cast<float>((b - a) / denom) : 0.0f;
  }

  return silhouettes;
}

}  // namespace

TEST(FastClustering, TestTwoClusters) {
  std::vector<float> features = {
      // point 0
      0.1,
      0.1,
      // point 2
      0.4,
      -0.5,
      // point 3
      0.6,
      -0.7,
      // point 1
      0.2,
      0.3,
  };

  FastClusteringConfig config;
  config.num_clusters = 2;

  FastClustering clustering(config);
  auto labels = clustering.Cluster(features.data(), 4, 2);
  int32_t k = 0;
  for (auto i : labels) {
    std::cout << "point " << k << ": label " << i << "\n";
    ++k;
  }
}

TEST(FastClustering, TestClusteringWithThreshold) {
  std::vector<float> features = {
      // point 0
      0.1,
      0.1,
      // point 2
      0.4,
      -0.5,
      // point 3
      0.6,
      -0.7,
      // point 1
      0.2,
      0.3,
  };

  FastClusteringConfig config;
  config.threshold = 0.5;

  FastClustering clustering(config);
  auto labels = clustering.Cluster(features.data(), 4, 2);
  int32_t k = 0;
  for (auto i : labels) {
    std::cout << "point " << k << ": label " << i << "\n";
    ++k;
  }
}

TEST(FastClustering, TestMoreClustersThanPoints) {
  const int32_t num_rows = 3;
  const int32_t num_cols = 2;

  for (int32_t num_clusters : {3, 4, 10}) {
    std::vector<float> features = {
        1.0, 0.0,
        0.0, 1.0,
        -1.0, 0.0,
    };

    FastClusteringConfig config;
    config.num_clusters = num_clusters;

    FastClustering clustering(config);
    std::vector<float> silhouettes;
    auto labels = clustering.Cluster(features.data(), num_rows, num_cols,
                                     &silhouettes);

    EXPECT_EQ(labels, (std::vector<int32_t>{0, 1, 2}))
        << "num_clusters: " << num_clusters;

    // Every cluster is a singleton
    EXPECT_EQ(silhouettes, (std::vector<float>{0, 0, 0}))
        << "num_clusters: " << num_clusters;
  }
}

TEST(FastClustering, TestSilhouetteTwoClusters) {
  std::vector<float> features = {
      // cluster A
      1.0, 0.0,
      0.99, 0.01,
      0.98, -0.02,
      // cluster B
      -1.0, 0.0,
      -0.99, 0.01,
      -0.98, -0.02,
  };
  const int32_t num_rows = 6;
  const int32_t num_cols = 2;

  FastClusteringConfig config;
  config.num_clusters = 2;

  FastClustering clustering(config);
  std::vector<float> silhouettes;
  auto labels = clustering.Cluster(features.data(), num_rows, num_cols,
                                   &silhouettes);

  ASSERT_EQ(labels.size(), static_cast<size_t>(num_rows));
  ASSERT_EQ(silhouettes.size(), static_cast<size_t>(num_rows));

  double sum = 0;
  for (float sil : silhouettes) {
    EXPECT_GE(sil, -1.0f);
    EXPECT_LE(sil, 1.0f);
    EXPECT_FALSE(std::isnan(sil));
    sum += sil;
  }
  EXPECT_GT(sum / num_rows, 0.5);
}

TEST(FastClustering, TestSilhouetteSingletonClusters) {
  // Two singleton clusters. Silhouette is undefined for
  // singletons, so we return 0 for those rows.
  std::vector<float> features = {
      1.0, 0.0,
      -1.0, 0.0,
  };
  const int32_t num_rows = 2;
  const int32_t num_cols = 2;

  FastClusteringConfig config;
  config.num_clusters = 2;

  FastClustering clustering(config);
  std::vector<float> silhouettes;
  auto labels = clustering.Cluster(features.data(), num_rows, num_cols,
                                   &silhouettes);

  ASSERT_EQ(labels.size(), static_cast<size_t>(num_rows));
  ASSERT_EQ(silhouettes.size(), static_cast<size_t>(num_rows));
  EXPECT_FLOAT_EQ(silhouettes[0], 0.0f);
  EXPECT_FLOAT_EQ(silhouettes[1], 0.0f);
}

TEST(FastClustering, TestSilhouetteSingleCluster) {
  // When we have only one cluster, we cannot calculate the
  // silhouette coefficient. So, we expect the unavailable
  // sentinel.
  std::vector<float> features = {
      1.0, 0.0,
      0.99, 0.01,
      0.98, -0.02,
  };
  const int32_t num_rows = 3;
  const int32_t num_cols = 2;

  FastClusteringConfig config;
  config.num_clusters = 1;

  FastClustering clustering(config);
  std::vector<float> silhouettes;
  auto labels = clustering.Cluster(features.data(), num_rows, num_cols,
                                   &silhouettes);

  ASSERT_EQ(labels.size(), static_cast<size_t>(num_rows));
  ASSERT_EQ(silhouettes.size(), static_cast<size_t>(num_rows));
  for (float sil : silhouettes) {
    EXPECT_FLOAT_EQ(sil, kSilhouetteUnavailable);
  }
}

TEST(FastClustering, TestSilhouetteMatchesExactCosineDistances) {
  // Three 2-D points at angles 0, 0.5, 1.05 rad with 2 clusters: {0, 1} and
  // {2}. Because hclust_fast(..., HCLUST_METHOD_COMPLETE, ...) overwrites the
  // condensed distance matrix in place with merged complete-linkage distances,
  // reading the mutated array inflated d(1, 2) from 1 - cos(0.55) to
  // 1 - cos(1.05) and reported silhouette[1] ~= 0.756 instead of ~= 0.170.
  const std::vector<float> raw_small = {
      std::cos(0.0f), std::sin(0.0f), std::cos(0.5f),
      std::sin(0.5f), std::cos(1.05f), std::sin(1.05f),
  };
  std::vector<float> features = raw_small;

  FastClusteringConfig config;
  config.num_clusters = 2;

  FastClustering clustering(config);
  std::vector<float> silhouettes;
  auto labels = clustering.Cluster(features.data(), 3, 2, &silhouettes);

  ASSERT_EQ(labels.size(), 3u);
  ASSERT_EQ(silhouettes.size(), 3u);

  auto expected = ComputeReferenceSilhouettes(raw_small, 3, 2, labels);
  for (int32_t i = 0; i != 3; ++i) {
    EXPECT_NEAR(silhouettes[i], expected[i], 1e-5f) << "row " << i;
  }

  // Multi-cluster 19-D case exercising arbitrary clusters and non-symmetric
  // merges where in-place mutation of distance corrupts silhouette scores.
  const int32_t num_rows = 16;
  const int32_t num_cols = 19;
  const std::vector<float> raw_multi =
      MakeDeterministicEmbeddings(num_rows, num_cols, 3, 2u);

  std::vector<float> multi_buf = raw_multi;
  FastClusteringConfig multi_config;
  multi_config.num_clusters = 3;
  FastClustering multi_clustering(multi_config);
  std::vector<float> multi_silhouettes;
  auto multi_labels = multi_clustering.Cluster(multi_buf.data(), num_rows,
                                               num_cols, &multi_silhouettes);

  ASSERT_EQ(multi_labels.size(), static_cast<size_t>(num_rows));
  ASSERT_EQ(multi_silhouettes.size(), static_cast<size_t>(num_rows));

  auto multi_expected =
      ComputeReferenceSilhouettes(raw_multi, num_rows, num_cols, multi_labels);
  for (int32_t i = 0; i != num_rows; ++i) {
    EXPECT_NEAR(multi_silhouettes[i], multi_expected[i], 1e-5f)
        << "multi row " << i;
  }
}

TEST(FastClustering, TestSilhouetteThresholdModeMatchesExactCosineDistances) {
  const int32_t num_rows = 24;
  const int32_t num_cols = 16;
  const std::vector<float> raw =
      MakeDeterministicEmbeddings(num_rows, num_cols, 4, 7u);

  std::vector<float> buf = raw;
  FastClusteringConfig config;
  config.num_clusters = -1;
  config.threshold = 0.7f;

  FastClustering clustering(config);
  std::vector<float> silhouettes;
  auto labels =
      clustering.Cluster(buf.data(), num_rows, num_cols, &silhouettes);

  ASSERT_EQ(labels.size(), static_cast<size_t>(num_rows));
  ASSERT_EQ(silhouettes.size(), static_cast<size_t>(num_rows));

  auto expected = ComputeReferenceSilhouettes(raw, num_rows, num_cols, labels);
  for (int32_t i = 0; i != num_rows; ++i) {
    EXPECT_NEAR(silhouettes[i], expected[i], 1e-5f) << "threshold row " << i;
  }
}

TEST(FastClustering, TestEdgeCasesAndIdenticalRows) {
  FastClusteringConfig config;
  config.num_clusters = 2;
  FastClustering clustering(config);

  std::vector<float> silhouettes = {1.0f};
  auto empty_labels = clustering.Cluster(nullptr, 0, 2, &silhouettes);
  EXPECT_TRUE(empty_labels.empty());
  EXPECT_TRUE(silhouettes.empty());

  std::vector<float> single = {3.0f, 4.0f};
  auto single_labels = clustering.Cluster(single.data(), 1, 2, &silhouettes);
  EXPECT_EQ(single_labels, (std::vector<int32_t>{0}));
  EXPECT_EQ(silhouettes, (std::vector<float>{0.0f}));

  // Identical unit vectors exercise the cosine_dissimilarity < 0 clamp and
  // zero-denominator silhouette guard.
  std::vector<float> identical = {
      1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
      1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
  };
  auto ident_labels = clustering.Cluster(identical.data(), 4, 3, &silhouettes);
  ASSERT_EQ(ident_labels.size(), 4u);
  ASSERT_EQ(silhouettes.size(), 4u);
  for (float s : silhouettes) {
    EXPECT_FLOAT_EQ(s, 0.0f);
  }

  // Include a zero vector row to verify normalization and silhouette handling.
  std::vector<float> with_zero = {
      0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f,
  };
  std::vector<float> with_zero_copy = with_zero;
  auto zero_labels =
      clustering.Cluster(with_zero.data(), 4, 3, &silhouettes);
  auto zero_expected =
      ComputeReferenceSilhouettes(with_zero_copy, 4, 3, zero_labels);
  for (int32_t i = 0; i != 4; ++i) {
    EXPECT_NEAR(silhouettes[i], zero_expected[i], 1e-5f) << "zero row " << i;
  }
  // Include a non-axis-aligned singleton alongside a multi-point cluster so
  // the singleton guard (counts[c] == 1 -> 0.0) is checked on a vector whose
  // normalized squared norm is not an exact power of two.
  std::vector<float> mixed_singleton = {
      1.0f,  0.1f,  0.0f,  0.99f, 0.12f, 0.01f,
      -0.6f, 0.7f,  0.3f,
  };
  std::vector<float> mixed_singleton_copy = mixed_singleton;
  auto mixed_labels =
      clustering.Cluster(mixed_singleton.data(), 3, 3, &silhouettes);
  auto mixed_expected =
      ComputeReferenceSilhouettes(mixed_singleton_copy, 3, 3, mixed_labels);
  for (int32_t i = 0; i != 3; ++i) {
    EXPECT_FALSE(std::isnan(silhouettes[i])) << "mixed row " << i;
    EXPECT_NEAR(silhouettes[i], mixed_expected[i], 1e-5f) << "mixed row " << i;
  }
}

TEST(FastClustering, TestBlockBoundariesAndSilhouetteParity) {
  // Exercise sizes below, at, and above the 128-row GEMM threshold and 64-row
  // strip block size, including non-multiple remainders. Verify both cluster
  // assignments (exact recovery of the 4 planted groups) and silhouette
  // accuracy.
  for (int32_t num_rows : {63, 64, 127, 128, 129, 192, 257}) {
    const int32_t num_cols = 37;
    std::vector<float> raw(static_cast<size_t>(num_rows) * num_cols);
    uint32_t state = static_cast<uint32_t>(num_rows + 11);
    for (int32_t i = 0; i != num_rows; ++i) {
      for (int32_t d = 0; d != num_cols; ++d) {
        state = state * 1664525u + 1013904223u;
        float noise = ((static_cast<float>(state >> 8) / 8388608.0f) - 1.0f) *
                      0.05f;
        raw[static_cast<size_t>(i) * num_cols + d] = noise;
      }

      raw[static_cast<size_t>(i) * num_cols + (i % 4)] += 1.0f;
    }

    std::vector<float> buf = raw;

    FastClusteringConfig config;
    config.num_clusters = 4;

    FastClustering clustering(config);
    std::vector<float> silhouettes;
    auto labels =
        clustering.Cluster(buf.data(), num_rows, num_cols, &silhouettes);

    ASSERT_EQ(labels.size(), static_cast<size_t>(num_rows));
    ASSERT_EQ(silhouettes.size(), static_cast<size_t>(num_rows));

    for (int32_t a = 0; a != 4; ++a) {
      for (int32_t b = a + 1; b != 4; ++b) {
        EXPECT_NE(labels[a], labels[b]) << "num_rows=" << num_rows;
      }
    }

    for (int32_t i = 0; i != num_rows; ++i) {
      EXPECT_EQ(labels[i], labels[i % 4])
          << "num_rows=" << num_rows << " row=" << i;
    }

    auto expected =
        ComputeReferenceSilhouettes(raw, num_rows, num_cols, labels);
    for (int32_t i = 0; i != num_rows; ++i) {
      EXPECT_NEAR(silhouettes[i], expected[i], 1e-5f)
          << "num_rows=" << num_rows << " row=" << i;
      EXPECT_GT(silhouettes[i], 0.5f)
          << "num_rows=" << num_rows << " row=" << i;
    }
  }

  // Exercise the non-negative cosine dissimilarity clamp in the GEMM strip
  // path: for D = 7, normalizing all-ones yields 7 * (1/sqrtf(7))^2 > 1.0f,
  // so an unclamped negative dissimilarity would merge points below
  // threshold = 0.0 instead of leaving 128 singleton clusters.
  {
    const int32_t num_rows = 128;
    const int32_t num_cols = 7;
    std::vector<float> identical(static_cast<size_t>(num_rows) * num_cols,
                                 1.0f);
    FastClusteringConfig config;
    config.num_clusters = -1;
    config.threshold = 0.0f;

    FastClustering clustering(config);
    std::vector<float> silhouettes;
    auto labels =
        clustering.Cluster(identical.data(), num_rows, num_cols, &silhouettes);
    ASSERT_EQ(labels.size(), static_cast<size_t>(num_rows));
    ASSERT_EQ(silhouettes.size(), static_cast<size_t>(num_rows));
    int32_t max_label = *std::max_element(labels.begin(), labels.end());
    EXPECT_EQ(max_label, num_rows - 1);
    for (float s : silhouettes) {
      EXPECT_FLOAT_EQ(s, 0.0f);
    }
  }

  // Exercise the GEMM centroid-dot path in ComputeSilhouettes (N >= 128 and
  // K >= 16) against the independent pairwise cosine reference.
  {
    const int32_t num_rows = 128;
    const int32_t num_cols = 40;
    const int32_t num_clusters = 20;
    std::vector<float> raw =
        MakeDeterministicEmbeddings(num_rows, num_cols, num_clusters, 99u);
    std::vector<float> buf = raw;

    FastClusteringConfig config;
    config.num_clusters = num_clusters;
    FastClustering clustering(config);
    std::vector<float> silhouettes;
    auto labels =
        clustering.Cluster(buf.data(), num_rows, num_cols, &silhouettes);
    ASSERT_EQ(labels.size(), static_cast<size_t>(num_rows));
    ASSERT_EQ(silhouettes.size(), static_cast<size_t>(num_rows));
    auto expected =
        ComputeReferenceSilhouettes(raw, num_rows, num_cols, labels);
    for (int32_t i = 0; i != num_rows; ++i) {
      EXPECT_NEAR(silhouettes[i], expected[i], 1e-5f) << "high-K row " << i;
    }
  }
}
}  // namespace sherpa_onnx
