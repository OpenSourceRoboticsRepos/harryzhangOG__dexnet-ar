// Harness for dexnet-ar's aruco.cpp, which is a code fragment: it has no
// includes and uses globals that the authors defined elsewhere
// ("intrinsics" with fx/fy/ppx/ppy/coeffs[5] and "ir" with
// get_height/get_width/get_data, i.e. librealsense-style objects, plus
// "axes_"). This file provides those symbols, includes the unmodified
// aruco.cpp, renders a synthetic image of a DICT_4X4_100 marker (33 mm, the
// markerLength_ hard-coded in aruco()) at a known pose, calls aruco() and
// compares the marker rotation it leaves in axes_ with the ground truth.
#include <opencv2/opencv.hpp>
#include <opencv2/aruco.hpp>
#include <Eigen/Geometry>
#include <cstdio>

struct Intrinsics { float fx, fy, ppx, ppy; float coeffs[5]; } intrinsics;
struct IrFrame {
    cv::Mat m;
    int get_height() const { return m.rows; }
    int get_width() const { return m.cols; }
    const void* get_data() const { return m.data; }
} ir;
cv::Mat axes_;

#include "aruco.cpp"   // upstream, unmodified

int main() {
    const int W = 640, H = 480;
    intrinsics = {600.f, 600.f, 320.f, 240.f, {0, 0, 0, 0, 0}};
    cv::Mat K = (cv::Mat_<double>(3, 3) << 600, 0, 320, 0, 600, 240, 0, 0, 1);
    const double L = 0.033;
    auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_100);
    // marker texture: 4x4 bits + black border = 6 cells, plus white margin
    cv::Mat mk; cv::aruco::drawMarker(dict, 7, 240, mk, 1);
    cv::Mat tex(400, 400, CV_8UC1, cv::Scalar(255));
    mk.copyTo(tex(cv::Rect(80, 80, 240, 240)));
    // ground-truth pose: marker z axis towards the camera (180 deg about x),
    // then tilted 25 deg about x and 10 deg about y
    cv::Mat Rflip, Rtilt;
    cv::Rodrigues(cv::Vec3d(CV_PI, 0, 0), Rflip);
    cv::Rodrigues(cv::Vec3d(0.436, 0.175, 0.0), Rtilt);
    cv::Vec3d rgt, tgt(0.02, -0.01, 0.30);
    cv::Rodrigues(Rtilt * Rflip, rgt);
    std::vector<cv::Point3f> obj = {{-L/2, L/2, 0}, {L/2, L/2, 0},
                                    {L/2, -L/2, 0}, {-L/2, -L/2, 0}};
    std::vector<cv::Point2f> img;
    cv::projectPoints(obj, rgt, tgt, K, cv::noArray(), img);
    std::vector<cv::Point2f> src = {{80, 80}, {320, 80}, {320, 320}, {80, 320}};
    cv::Mat Hm = cv::getPerspectiveTransform(src, img);
    cv::Mat frame;
    cv::warpPerspective(tex, frame, Hm, cv::Size(W, H), cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar(255));
    cv::GaussianBlur(frame, frame, cv::Size(3, 3), 0.8);
    cv::imwrite("/tmp/aruco_synthetic.png", frame);
    ir.m = frame;

    aruco();   // upstream function

    if (axes_.empty()) { std::printf("[aruco] no marker found by aruco()\n"); return 1; }
    cv::Mat Rgt; cv::Rodrigues(rgt, Rgt);
    cv::Mat Rerr = Rgt.t() * axes_;
    double ang = std::acos(std::min(1.0, std::max(-1.0, (cv::trace(Rerr)[0] - 1) / 2))) * 180 / CV_PI;
    std::printf("[aruco] aruco() left rotation axes_ =\n");
    for (int i = 0; i < 3; ++i)
        std::printf("   [% .4f % .4f % .4f]\n", axes_.at<double>(i, 0), axes_.at<double>(i, 1), axes_.at<double>(i, 2));
    // translation is local to aruco(); recompute it with the same calls to report it
    std::vector<std::vector<cv::Point2f>> c; std::vector<int> ids;
    cv::aruco::detectMarkers(frame, dict, c, ids);
    std::vector<cv::Vec3d> rv, tv;
    cv::aruco::estimatePoseSingleMarkers(c, (float)L, K, cv::Mat::zeros(5, 1, CV_64F), rv, tv);
    std::printf("[aruco] ids=%d (expected 7) t=(%.4f %.4f %.4f) gt=(%.4f %.4f %.4f) rot err=%.2f deg\n",
                ids.empty() ? -1 : ids[0], tv[0][0], tv[0][1], tv[0][2], tgt[0], tgt[1], tgt[2], ang);
    bool ok = !ids.empty() && ids[0] == 7 && ang < 3.0 && cv::norm(tv[0] - tgt) < 0.01;
    std::printf("[aruco] %s\n", ok ? "OK" : "MISMATCH");
    return ok ? 0 : 1;
}
