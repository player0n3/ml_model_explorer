#!/bin/bash
# SpiderFoot Setup Script for macOS
# Run this in your home directory or SpiderFoot directory

echo "🕷️  SpiderFoot macOS Setup Script"
echo "=================================="

# Check if we're in the right directory
if [[ ! -f "sfwebui.py" ]]; then
    echo "❌ Not in SpiderFoot directory. Please run this from your SpiderFoot folder."
    echo "Usage: cd ~/spiderfoot && ./setup_spiderfoot_for_mac.sh"
    exit 1
fi

echo "✅ Found SpiderFoot directory"

# Check Python version
echo "🔍 Checking Python..."
python3 --version
if [ $? -ne 0 ]; then
    echo "❌ Python3 not found. Please install Python 3.7+ first."
    echo "Install via: brew install python3"
    exit 1
fi

# Check pip
echo "🔍 Checking pip..."
python3 -m pip --version
if [ $? -ne 0 ]; then
    echo "❌ pip not found. Installing pip..."
    curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py
    python3 get-pip.py --user
    rm get-pip.py
fi

# Install dependencies
echo "📦 Installing SpiderFoot dependencies..."
python3 -m pip install --user -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✅ Dependencies installed successfully!"
else
    echo "⚠️  Some dependencies may have failed. Trying alternative installation..."
    python3 -m pip install --user cherrypy requests netaddr dnspython secure cryptography
fi

# Create start script
echo "📝 Creating start script..."
cat > start_spiderfoot.sh << 'EOF'
#!/bin/bash
echo "🕷️  Starting SpiderFoot..."
echo "🌐 Will be available at: http://127.0.0.1:5001"
echo "🛑 Press Ctrl+C to stop"
echo ""
python3 sfwebui.py
EOF

chmod +x start_spiderfoot.sh

echo ""
echo "🎉 Setup complete!"
echo ""
echo "To start SpiderFoot:"
echo "  ./start_spiderfoot.sh"
echo ""
echo "Or manually:"
echo "  python3 sfwebui.py"
echo ""
echo "Then open: http://127.0.0.1:5001"