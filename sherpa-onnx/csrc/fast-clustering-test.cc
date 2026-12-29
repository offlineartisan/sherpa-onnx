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
}
}  // namespace sherpa_onnx
