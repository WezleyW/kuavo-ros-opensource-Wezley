cmake_minimum_required(VERSION 3.0.2)
project(kuavo_sim_scenarios)
find_package(catkin REQUIRED)
catkin_package()
catkin_install_python(PROGRAMS scripts/set_robot_pose.py scripts/verify_alignment.py scripts/initialize_head_pose.py
  scripts/collect_sort_box.py
  scripts/analyze_collect_demos.py
  scripts/report_collection_quality.py
  ../demo/examples_code/record_data/vr_rosbag_recorder.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(FILES
  scripts/record_sort_box_bag.py
  scripts/sort_box_planning.py
  scripts/collection_randomization.py
  scripts/collection_batch.py
  scripts/episode_initial_state.py
  ../demo/examples_code/record_data/record_topics.json
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch config DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
install(FILES CONTROL_CHANGES.md SCENE_COLLECTION_CHANGES.md
  STRICT_ALIGNMENT.json PRESERVED_MODELS.json
  AUTOMATED_COLLECTION.md
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
