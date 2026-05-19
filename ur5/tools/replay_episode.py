# Thin wrapper to keep public path as `ur5.tools.replay_episode`
from ur5.rfm.tools.replay_episode import *  # re-export
from ur5.rfm.tools.replay_episode import main as main

if __name__ == "__main__":
    main()

