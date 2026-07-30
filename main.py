from pathlib import Path

from twitch_chat_tts.cli import main, ensure_config_or_setup
import sys
if __name__ == "__main__":
    
    login_path = Path("twitch_config.env")
    
    if len(sys.argv) == 1 or (len(sys.argv) == 2 and sys.argv[1] in ("run",)):
        ensure_config_or_setup(login_path)
    
    if len(sys.argv) == 1:
        sys.argv.append("run")
    main()
