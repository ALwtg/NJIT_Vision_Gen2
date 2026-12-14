cmake_minimum_required(VERSION 3.16)

find_package(yaml-cpp REQUIRED)

add_subdirectory(serial)

# 创建目标 io
add_library(io STATIC 
    hikrobot/hikrobot.cpp    
    mindvision/mindvision.cpp  
    usbcamera/usbcamera.cpp  
    camera.cpp
    cboard.cpp
    xbh_cboard.cpp
    dm_imu/dm_imu.cpp
    gimbal/gimbal.cpp
)

# hikrobot
target_include_directories(io PUBLIC hikrobot/include)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
  target_link_directories(io PUBLIC hikrobot/lib/amd64)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
  target_link_directories(io PUBLIC hikrobot/lib/arm64)
else()
  message(FATAL_ERROR "Unsupported architecture: ${CMAKE_HOST_SYSTEM_PROCESSOR}!")
endif()

# mindvision
target_include_directories(io PUBLIC mindvision/include)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
  target_link_directories(io PUBLIC mindvision/lib/amd64)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
  target_link_directories(io PUBLIC mindvision/lib/arm64)
else()
  message(FATAL_ERROR "Unsupported architecture: ${CMAKE_HOST_SYSTEM_PROCESSOR}!")
endif()

target_link_libraries(io MvCameraControl MVSDK usb-1.0 yaml-cpp serial)

################## 检查 ROS 环境 ##################
find_package(ament_cmake QUIET)
find_package(rclcpp QUIET)
find_package(std_msgs QUIET)
find_package(rosidl_typesupport_cpp QUIET)
find_package(sp_msgs QUIET)

# can_command 只用 rclcpp + std_msgs，不依赖 sp_msgs，因此单独判断，
# 这样即使镜像里没有 sp_msgs 也能编出 CAN 指令汇聚节点
if(ament_cmake_FOUND AND rclcpp_FOUND AND std_msgs_FOUND AND rosidl_typesupport_cpp_FOUND)
    message(STATUS "ROS2 environment found: building can_command_node.")

    target_sources(io PRIVATE ros2/can_command.cpp)

    # 供 io 及其使用方（如 xbh_cboard）判断是否编进了 ROS2 通路
    target_compile_definitions(io PUBLIC IO_HAS_ROS2)

    include_directories(${std_msgs_INCLUDE_DIRS})
    ament_target_dependencies(io rclcpp std_msgs)

    # CAN 指令汇聚节点的独立入口（薄 main，逻辑在 io/ros2/can_command.cpp）
    add_executable(can_command_node can_command_node.cpp)
    target_link_libraries(can_command_node ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io)
    ament_target_dependencies(can_command_node rclcpp std_msgs)
    # 与其它可执行文件保持一致，产物落在 build/ 根目录：./build/can_command_node
    set_target_properties(can_command_node PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
else()
    message(WARNING "ROS2 not found, skipping can_command_node.")
endif()

# 依赖自定义消息包 sp_msgs 的部分（与导航侧互通）单独判断
if(ament_cmake_FOUND AND rclcpp_FOUND AND std_msgs_FOUND AND rosidl_typesupport_cpp_FOUND AND sp_msgs_FOUND)
    message(STATUS "ROS2 environment found, compiling sp_msgs-related code.")

    # 添加 ROS2 相关的文件
    target_sources(io PRIVATE ros2/publish2nav.cpp ros2/ros2.cpp ros2/subscribe2nav.cpp)

    # 设置 ROS2 依赖
    ament_target_dependencies(io sp_msgs)
else()
    message(WARNING "sp_msgs not found, skipping ROS2 sp_msgs code.")
endif()
