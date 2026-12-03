"""Launch the stock LeTools policy with ROS Noetic in its Conda interpreter."""
import logging
import os
from pathlib import Path
import runpy
import sys
import tempfile


def configure_ros_logging():
    if sys.version_info >= (3, 11):
        # Focal Noetic's ROS caller lookup can loop at the outermost stack frame
        # on modern Python. Use Python's native caller lookup in this process.
        from rosgraph.roslogging import RospyLogger
        RospyLogger.findCaller = logging.Logger.findCaller


def preflight(config):
    # Exercise the first logging call as well as the compressed camera and
    # policy dependencies before launching a simulation or allocating a run.
    logging.getLogger('kuavo_eval_preflight').warning('Checking LeTools environment')
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        import rospy, rosbag, gymnasium, cv2, torch, lerobot
        from cv_bridge import CvBridge
        from kuavo_deploy.kuavo_env.KuavoBaseRosEnv import KuavoBaseRosEnv
        from kuavo_deploy.config import load_kuavo_config
        cfg = load_kuavo_config(config, task='auto_test')
        if torch.device(cfg.inference.device).type == 'cuda':
            torch.empty(1, device=cfg.inference.device)


if __name__ == '__main__':
    configure_ros_logging()
    if sys.argv[1] == '--preflight':
        preflight(sys.argv[2])
    else:
        sys.argv = sys.argv[1:]
        sys.path[0] = str(Path(sys.argv[0]).resolve().parent)
        runpy.run_path(sys.argv[0], run_name='__main__')
