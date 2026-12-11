#pragma once

#include <map>
#include <pluginlib/class_loader.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/rclcpp.hpp>

#include "vision/vision_manager_parameters.hpp"
#include "vision/vision_plugin.hpp"

struct VisionPluginStruct {
  // add more relevant fields when necessary
  pluginlib::UniquePtr<vision::VisionPlugin> plugin_instance_;
};

using VisionPluginMap = std::map<std::string, VisionPluginStruct>;

namespace vision
{

class VisionManager : public rclcpp::Node
{
public:
  explicit VisionManager(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

  /// Creates plugins specified at startup from ROS params
  void init_plugins();

  // TODO: create a method to return the list of active plugins
private:
  /// ClassLoader for dynamically creating VisionPlugins
  pluginlib::ClassLoader<VisionPlugin> plugin_loader_;
  /// VisionPlugin instance; key is the plugin name, value is the plugin instance
  VisionPluginMap plugin_map_;

  /// param listener from generate_parameter_library
  std::shared_ptr<vision_manager::ParamListener> param_listener_;
  /// loaded params object. See vision_manager_params.schema.yaml
  vision_manager::Params params_;
};

}  // namespace vision
