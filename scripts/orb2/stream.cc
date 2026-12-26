// External process adapter. Never link ORB-SLAM2 into the Return Map package.
#include "System.h"
#include <sys/resource.h>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

long long peak_bytes() {
    struct rusage stats{};
    getrusage(RUSAGE_SELF, &stats);
#ifdef __APPLE__
    return stats.ru_maxrss;
#else
    return stats.ru_maxrss * 1024LL;
#endif
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const bool stereo = std::string(argv[3]) == "stereo";
    const int width = std::stoi(argv[4]);
    cv::setNumThreads(1);
    ORB_SLAM2::System slam(argv[1], argv[2], stereo ? ORB_SLAM2::System::STEREO :
                           ORB_SLAM2::System::RGBD, false);
    std::cout << "\n@ready " << peak_bytes() << std::endl;
    std::string left, other;
    double stamp;
    while (std::cin >> stamp >> std::quoted(left) >> std::quoted(other)) {
        cv::Mat a = cv::imread(left, cv::IMREAD_UNCHANGED);
        cv::Mat b = cv::imread(other, cv::IMREAD_UNCHANGED);
        if (a.empty() || b.empty() || a.size() != b.size()) return 3;
        if (width != a.cols) {
            cv::Size size(width, int(std::round(double(width)*a.rows/a.cols)));
            cv::resize(a,a,size,0,0,cv::INTER_AREA);
            cv::resize(b,b,size,0,0,stereo ? cv::INTER_AREA : cv::INTER_NEAREST_EXACT);
        }
        auto pose = stereo ? slam.TrackStereo(a,b,stamp) : slam.TrackRGBD(a,b,stamp);
        std::cout << "\n@pose " << slam.GetTrackingState() << ' ' << peak_bytes();
        if (!pose.empty()) {
            cv::Mat world = pose.inv();
            for (int i=0; i<4; ++i)
                for (int j=0; j<4; ++j) std::cout << ' ' << std::setprecision(10) << world.at<float>(i,j);
        }
        std::cout << std::endl;
    }
    slam.Shutdown();
    std::cout << "\n@closed " << peak_bytes() << std::endl;
}
