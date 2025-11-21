#!/bin/bash
# start virtual framebuffer (X server)
# with this:
if ! pgrep Xvfb >/dev/null; then
    Xvfb :0 -screen 0 1920x1080x24 &
else
    echo "Xvfb already running, skipping..."
fi

# small delay
sleep 2

# start window manager (optional)
startxfce4 &

# start VNC server bound to same display
x11vnc -display :0 -rfbport 5900 -rfbauth ~/.vnc/passwd -forever -shared -nopw &

# start noVNC server on port 9090
websockify --web /usr/share/novnc/ 9090 localhost:5900 &

echo "✅ VNC running on port 5900, noVNC on http://<your-host-ip>:9090"
echo "Display is :0"
export DISPLAY=:0

# start bash shell to keep container alive
exec /bin/bash

tail -f /dev/null
