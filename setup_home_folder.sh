#!/bin/bash
# Setup script for your home folder
# You can download this and run it on your Mac

echo "🏠 Setting up home folder improvements..."

# Create useful directories if they don't exist
mkdir -p ~/Scripts
mkdir -p ~/Downloads/Tools
mkdir -p ~/Documents/Projects

# Create a convenient spiderfoot launcher
cat > ~/Scripts/start_spiderfoot.sh << 'EOF'
#!/bin/bash
echo "🕷️  Starting SpiderFoot..."
cd ~/spiderfoot
python3 sfwebui.py
EOF

chmod +x ~/Scripts/start_spiderfoot.sh

# Create aliases for easier navigation
cat >> ~/.zshrc << 'EOF'

# Custom aliases for easy navigation
alias spider='cd ~/spiderfoot && python3 sfwebui.py'
alias home='cd ~'
alias scripts='cd ~/Scripts'
alias projects='cd ~/Documents/Projects'
EOF

echo "✅ Home folder setup complete!"
echo "📋 What was created:"
echo "  - ~/Scripts/ directory"
echo "  - ~/Downloads/Tools/ directory"
echo "  - ~/Documents/Projects/ directory"
echo "  - ~/Scripts/start_spiderfoot.sh launcher"
echo "  - Custom aliases in ~/.zshrc"
echo ""
echo "🔄 Restart your terminal or run: source ~/.zshrc"
echo "🕷️  Now you can start SpiderFoot by typing: spider"