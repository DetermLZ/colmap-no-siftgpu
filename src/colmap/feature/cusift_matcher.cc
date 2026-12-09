// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/feature/cusift_matcher.h"

#include "colmap/feature/cusift.h"
#include "colmap/feature/sift.h"
#include "colmap/geometry/pose.h"
#include "colmap/scene/camera.h"
#include "colmap/scene/two_view_geometry.h"
#include "colmap/util/logging.h"

#ifdef COLMAP_CUSIFT_ENABLED
#include "colmap/util/cuda.h"
#endif

#include <algorithm>
#include <limits>
#include <optional>
#include <vector>

#ifdef COLMAP_CUSIFT_ENABLED
// No CUDA headers: colmap_feature takes no CUDA runtime dependency.
#include "cusift_device.h"
#include "matcher_gemm.h"
#endif  // COLMAP_CUSIFT_ENABLED

namespace colmap {
namespace {

#ifdef COLMAP_CUSIFT_ENABLED

// COLMAP's one-way SIFT acceptance (sift.h), applied to the GEMM's top-2
// reduction keys of one query descriptor.
struct GemmTop2Acceptance {
  SiftMatchAcceptance sift;
  bool angular = true;

  bool Accepts(const GemmTop2& top2, const int k) const {
    if (angular) {
      // The brute-force reference seeds the runner-up at dot 0, so a missing
      // or non-positive runner-up counts as dot 0.
      return sift.AcceptsAngular(top2.best[k], std::max(top2.second[k], 0.0f));
    }
    // A missing runner-up is at FLT_MAX, as in the index matcher.
    constexpr float kMissing = std::numeric_limits<float>::max();
    const float second_sq_dist =
        top2.second[k] == -kMissing
            ? kMissing
            : SqDistanceFromGemmKey(top2.sqNorm[k], top2.second[k]);
    return sift.AcceptsL2(SqDistanceFromGemmKey(top2.sqNorm[k], top2.best[k]),
                          second_sq_dist);
  }
};

// Which model guides the matching of a verified pair, chosen as COLMAP's CPU
// matcher does (sift.cc, SiftCPUFeatureMatcher::MatchGuided): the essential
// matrix whenever the intrinsics are known, from priors or from the two-view
// solver, else the fundamental matrix or the homography of the configuration.
// Empty when the pair has no usable model.
std::optional<GemmGuideType> GuideTypeFor(const TwoViewGeometry& geometry) {
  if (geometry.E.has_value() &&
      (geometry.config == TwoViewGeometry::CALIBRATED ||
       geometry.config == TwoViewGeometry::CALIBRATED_RIG ||
       (geometry.config == TwoViewGeometry::UNCALIBRATED &&
        (geometry.camera1.has_value() || geometry.camera2.has_value())))) {
    return kGemmGuideEssential;
  }
  if (geometry.config == TwoViewGeometry::UNCALIBRATED &&
      geometry.F.has_value()) {
    return kGemmGuideFundamental;
  }
  if ((geometry.config == TwoViewGeometry::PLANAR ||
       geometry.config == TwoViewGeometry::PANORAMIC ||
       geometry.config == TwoViewGeometry::PLANAR_OR_PANORAMIC) &&
      geometry.H.has_value()) {
    return kGemmGuideHomography;
  }
  return std::nullopt;
}

// Per-keypoint geometry in the layout of GemmGuide::geom1 / geom2. For the
// essential matrix: the bearing and its pixel Jacobian, with keypoints the
// camera cannot unproject marked invalid. Otherwise the pixel itself.
void FillGuideGeometry(const GemmGuideType type,
                       const Camera& camera,
                       const FeatureKeypoints& keypoints,
                       std::vector<float>* geom) {
  geom->assign(keypoints.size() * kGemmGuideStride, 0.0f);
  for (size_t i = 0; i < keypoints.size(); ++i) {
    float* g = geom->data() + i * kGemmGuideStride;
    const FeatureKeypoint& keypoint = keypoints[i];
    if (type != kGemmGuideEssential) {
      g[0] = keypoint.x;
      g[1] = keypoint.y;
      g[2] = 1.0f;
      g[3] = 1.0f;  // d x / d x
      g[6] = 1.0f;  // d y / d y
      g[9] = 1.0f;
      continue;
    }
    const std::optional<CamRayWithJac> ray =
        camera.CamRayFromImgWithJac(Eigen::Vector2d(keypoint.x, keypoint.y));
    if (!ray.has_value()) {
      continue;  // g[9] == 0: no pair of this keypoint passes
    }
    for (int r = 0; r < 3; ++r) {
      g[r] = static_cast<float>(ray->ray(r));
      g[3 + 2 * r] = static_cast<float>(ray->jacobian(r, 0));
      g[4 + 2 * r] = static_cast<float>(ray->jacobian(r, 1));
    }
    g[9] = 1.0f;
  }
}

// Uploads COLMAP's row-major uint8 descriptors as they are, without per-row
// normalization: the reference (FindBestMatchesOneWayBruteForce) ranks on the
// raw inner product with a fixed 512^2 norm, and normalizing would re-rank
// near-ties.

class CusiftFeatureMatcher : public FeatureMatcher {
 public:
  // `device` is the GPU Create bound; Match binds its calling thread to it
  // again (the cuBLAS handle and the device buffers live there).
  CusiftFeatureMatcher(const FeatureMatchingOptions& options, const int device)
      : options_(options),
        device_(device),
        acceptance_(CheckedAcceptance(options)) {}

  static std::unique_ptr<FeatureMatcher> Create(
      const FeatureMatchingOptions& options) {
    BindCusiftDevice(options.gpu_index);
    auto matcher = std::make_unique<CusiftFeatureMatcher>(
        options, cusift::CurrentDevice());
    // Size the device buffers once when the worker has clamped
    // max_num_matches to the largest keypoint count
    // (feature_matching_utils.cc): growing them later calls cudaFree, which
    // synchronises the whole device.
    if (options.cusift->reserve_max_num_matches) {
      matcher->gemm_.Reserve(options.max_num_matches);
    }
    return matcher;
  }

  void Match(const Image& image1,
             const Image& image2,
             FeatureMatches* matches) override {
    THROW_CHECK_NOTNULL(matches);
    THROW_CHECK_NOTNULL(image1.descriptors);
    THROW_CHECK_NOTNULL(image2.descriptors);
    THROW_CHECK_EQ(image1.descriptors->type, FeatureExtractorType::SIFT);
    THROW_CHECK_EQ(image2.descriptors->type, FeatureExtractorType::SIFT);
    // The upload reads 128 bytes per row.
    THROW_CHECK_EQ(image1.descriptors->data.cols(), kSiftDescriptorDim);
    THROW_CHECK_EQ(image2.descriptors->data.cols(), kSiftDescriptorDim);

    SetBestCudaDevice(device_);
    matches->clear();
    const int n1 = static_cast<int>(image1.descriptors->data.rows());
    const int n2 = static_cast<int>(image2.descriptors->data.rows());
    if (n1 == 0 || n2 == 0) {
      return;
    }

    gemm_.Top2(image1.descriptors->data.data(),
               n1,
               image2.descriptors->data.data(),
               n2,
               acceptance_.angular ? kGemmDistanceAngular : kGemmDistanceL2,
               options_.sift->cross_check,
               rows_,
               cols_);
    AcceptMatches(matches);
  }

  // The unguided search again, with every pair that is off the verified
  // two-view model by more than max_error pixels demoted to the worst
  // distance; the result replaces the pair's inlier matches. The same models,
  // residuals and thresholds as COLMAP's CPU matcher, evaluated in fp32 on the
  // device.
  void MatchGuided(const double max_error,
                   const Image& image1,
                   const Image& image2,
                   TwoViewGeometry* two_view_geometry) override {
    THROW_CHECK_NOTNULL(two_view_geometry);
    THROW_CHECK_NOTNULL(image1.descriptors);
    THROW_CHECK_NOTNULL(image2.descriptors);
    THROW_CHECK_NOTNULL(image1.keypoints);
    THROW_CHECK_NOTNULL(image2.keypoints);
    THROW_CHECK_EQ(image1.descriptors->type, FeatureExtractorType::SIFT);
    THROW_CHECK_EQ(image2.descriptors->type, FeatureExtractorType::SIFT);
    THROW_CHECK_EQ(image1.descriptors->data.cols(), kSiftDescriptorDim);
    THROW_CHECK_EQ(image2.descriptors->data.cols(), kSiftDescriptorDim);
    // The geometry is indexed by descriptor row.
    THROW_CHECK_EQ(image1.keypoints->size(), image1.descriptors->data.rows());
    THROW_CHECK_EQ(image2.keypoints->size(), image2.descriptors->data.rows());

    two_view_geometry->inlier_matches.clear();
    const std::optional<GemmGuideType> type = GuideTypeFor(*two_view_geometry);
    if (!type.has_value()) {
      return;
    }

    // The intrinsics the solver estimated where available, else the given
    // cameras.
    THROW_CHECK(two_view_geometry->camera1.has_value() ||
                image1.camera != nullptr);
    THROW_CHECK(two_view_geometry->camera2.has_value() ||
                image2.camera != nullptr);
    const Camera& camera1 = two_view_geometry->camera1.has_value()
                                ? *two_view_geometry->camera1
                                : *image1.camera;
    const Camera& camera2 = two_view_geometry->camera2.has_value()
                                ? *two_view_geometry->camera2
                                : *image2.camera;
    Eigen::Matrix3d model;
    if (*type == kGemmGuideEssential) {
      model = *two_view_geometry->E;
    } else if (*type == kGemmGuideFundamental) {
      model = *two_view_geometry->F;
    } else {
      // A homography over pixels is not a model for a spherical camera.
      THROW_CHECK(!camera1.IsSpherical());
      THROW_CHECK(!camera2.IsSpherical());
      model = *two_view_geometry->H;
    }

    const int n1 = static_cast<int>(image1.descriptors->data.rows());
    const int n2 = static_cast<int>(image2.descriptors->data.rows());
    if (n1 == 0 || n2 == 0) {
      return;
    }

    FillGuideGeometry(*type, camera1, *image1.keypoints, &geom1_);
    FillGuideGeometry(*type, camera2, *image2.keypoints, &geom2_);
    GemmGuide guide;
    guide.type = *type;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        guide.model[3 * r + c] = static_cast<float>(model(r, c));
      }
    }
    guide.maxSqError = static_cast<float>(max_error * max_error);
    guide.geom1 = geom1_.data();
    guide.geom2 = geom2_.data();

    SetBestCudaDevice(device_);
    gemm_.Top2(image1.descriptors->data.data(),
               n1,
               image2.descriptors->data.data(),
               n2,
               acceptance_.angular ? kGemmDistanceAngular : kGemmDistanceL2,
               options_.sift->cross_check,
               rows_,
               cols_,
               &guide);
    AcceptMatches(&two_view_geometry->inlier_matches);
  }

 private:
  static GemmTop2Acceptance CheckedAcceptance(
      const FeatureMatchingOptions& options) {
    // Includes use_gpu, for callers that skip Check().
    THROW_CHECK(options.Check())
        << "invalid options for the cusift matcher; the reason is logged above";
    return {{static_cast<float>(options.sift->max_ratio),
             static_cast<float>(options.sift->max_distance)},
            options.cusift->distance_type == CusiftDistanceType::ANGULAR};
  }

  // Keeps each image1 descriptor's best candidate that passes the one-way test
  // and, with cross_check, is the best of its candidate in turn (and, with
  // cross_check_reverse_ratio, passes the one-way test in that direction too).
  // Stops after max_num_matches in image1 order, as SiftGPU does
  // (SiftMatchCU::GetBestMatch).
  void AcceptMatches(FeatureMatches* matches) const {
    const bool cross_check = options_.sift->cross_check;
    const bool reverse_test = options_.cusift->cross_check_reverse_ratio;
    const size_t max_num_matches =
        static_cast<size_t>(options_.max_num_matches);
    for (int i = 0; i < static_cast<int>(rows_.bestIdx.size()) &&
                    matches->size() < max_num_matches;
         ++i) {
      const int j = rows_.bestIdx[i];
      if (j < 0 || !acceptance_.Accepts(rows_, i)) {
        continue;
      }
      if (cross_check && (cols_.bestIdx[j] != i ||
                          (reverse_test && !acceptance_.Accepts(cols_, j)))) {
        continue;
      }
      matches->emplace_back(static_cast<point2D_t>(i),
                            static_cast<point2D_t>(j));
    }
  }

  const FeatureMatchingOptions options_;
  const int device_;
  const GemmTop2Acceptance acceptance_;
  // cuBLAS handle and device buffers, freed when the matcher is destroyed.
  GemmMatcher gemm_;
  // Top-2 results of the last pair, kept to reuse their allocations.
  GemmTop2 rows_;
  GemmTop2 cols_;
  // Per-keypoint geometry of the last guided pair, kept likewise.
  std::vector<float> geom1_;
  std::vector<float> geom2_;
};

#endif  // COLMAP_CUSIFT_ENABLED

}  // namespace

bool CusiftMatchingOptions::Check() const {
  CHECK_OPTION(distance_type == CusiftDistanceType::L2 ||
               distance_type == CusiftDistanceType::ANGULAR);
  return true;
}

float SqDistanceFromGemmKey(const float sq_norm, const float key) {
  return std::max(0.0f, sq_norm - key);
}

std::unique_ptr<FeatureMatcher> CreateCusiftFeatureMatcher(
    const FeatureMatchingOptions& options) {
#ifdef COLMAP_CUSIFT_ENABLED
  LOG(INFO) << "Creating cusift GEMM feature matcher";
  return CusiftFeatureMatcher::Create(options);
#else
  LOG(ERROR) << "COLMAP was built without cusift (CUSIFT_ENABLED, which needs "
                "CUDA >= 11.2)";
  return nullptr;
#endif  // COLMAP_CUSIFT_ENABLED
}

}  // namespace colmap
