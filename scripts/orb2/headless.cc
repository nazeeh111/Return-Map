// No OpenGL context in the replay worker. The ORB-SLAM2 System starts with bUseViewer=false.
#include "System.h"
#include "MapDrawer.h"
#include "Viewer.h"

namespace ORB_SLAM2 {
MapDrawer::MapDrawer(Map* map, const std::string&) : mpMap(map) {}
void MapDrawer::SetCurrentCameraPose(const cv::Mat&) {}
Viewer::Viewer(System*, FrameDrawer*, MapDrawer*, Tracking*, const std::string&) {}
void Viewer::Run() { std::abort(); }
void Viewer::RequestFinish() {}
void Viewer::RequestStop() {}
bool Viewer::isFinished() { return true; }
bool Viewer::isStopped() { return true; }
void Viewer::Release() {}
}
