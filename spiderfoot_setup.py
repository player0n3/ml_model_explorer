#!/usr/bin/env python3
"""
SpiderFoot Setup Script
Automated installation and setup for SpiderFoot OSINT tool
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def print_header():
    """Print setup header"""
    print("=" * 70)
    print("🕷️  SPIDERFOOT OSINT TOOL - AUTOMATED SETUP")
    print("=" * 70)
    print()

def check_python_version():
    """Check if Python version is compatible"""
    print("🔍 Checking Python version...")
    
    version = sys.version_info
    if version.major == 3 and version.minor >= 7:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} - Incompatible")
        print("📋 SpiderFoot requires Python 3.7 or higher")
        return False

def check_pip():
    """Check if pip is available"""
    print("\n🔍 Checking pip installation...")
    
    try:
        result = subprocess.run([sys.executable, "-m", "pip", "--version"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ pip is available: {result.stdout.strip()}")
            return True
    except Exception as e:
        print(f"❌ pip check failed: {e}")
    
    return False

def install_dependencies():
    """Install SpiderFoot dependencies"""
    print("\n📦 Installing SpiderFoot dependencies...")
    
    # Check if requirements.txt exists
    if not os.path.exists("requirements.txt"):
        print("❌ requirements.txt not found. Make sure you're in the SpiderFoot directory.")
        return False
    
    try:
        # Install dependencies
        print("⏳ Installing packages (this may take a few minutes)...")
        
        cmd = [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]
        
        # Try user installation if regular fails
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            print("⚠️  Regular pip install failed, trying user installation...")
            cmd.append("--user")
            result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Dependencies installed successfully!")
            return True
        else:
            print(f"❌ Installation failed:")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"❌ Installation error: {e}")
        return False

def create_start_script():
    """Create a convenient start script"""
    print("\n📝 Creating start script...")
    
    system = platform.system()
    
    if system == "Darwin" or system == "Linux":  # macOS or Linux
        script_content = '''#!/bin/bash
echo "🕷️  Starting SpiderFoot Web Interface..."
echo "📍 SpiderFoot will be available at: http://127.0.0.1:5001"
echo "🛑 Press Ctrl+C to stop SpiderFoot"
echo ""
python3 sfwebui.py
'''
        script_name = "start_spiderfoot.sh"
        
        with open(script_name, "w") as f:
            f.write(script_content)
        
        # Make executable
        os.chmod(script_name, 0o755)
        
    else:  # Windows
        script_content = '''@echo off
echo 🕷️  Starting SpiderFoot Web Interface...
echo 📍 SpiderFoot will be available at: http://127.0.0.1:5001
echo 🛑 Press Ctrl+C to stop SpiderFoot
echo.
python sfwebui.py
pause
'''
        script_name = "start_spiderfoot.bat"
        
        with open(script_name, "w") as f:
            f.write(script_content)
    
    print(f"✅ Created {script_name}")
    return script_name

def test_spiderfoot():
    """Test if SpiderFoot can start"""
    print("\n🧪 Testing SpiderFoot installation...")
    
    try:
        # Test import of main modules
        cmd = [sys.executable, "-c", "import cherrypy, requests, netaddr; print('Core modules OK')"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            print("✅ Core modules test passed")
            return True
        else:
            print(f"❌ Module test failed: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("⚠️  Module test timed out")
        return False
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False

def print_usage_guide():
    """Print usage instructions"""
    system = platform.system()
    
    print("\n" + "=" * 70)
    print("🎉 SPIDERFOOT SETUP COMPLETE!")
    print("=" * 70)
    
    print("\n📋 HOW TO START SPIDERFOOT:")
    print("-" * 30)
    
    if system == "Darwin" or system == "Linux":
        print("Option 1 - Use the start script:")
        print("   ./start_spiderfoot.sh")
        print()
        print("Option 2 - Manual start:")
        print("   python3 sfwebui.py")
    else:
        print("Option 1 - Use the start script:")
        print("   start_spiderfoot.bat")
        print()
        print("Option 2 - Manual start:")
        print("   python sfwebui.py")
    
    print("\n📍 ACCESS SPIDERFOOT:")
    print("-" * 20)
    print("🌐 Web Interface: http://127.0.0.1:5001")
    print("🌐 Alternative: http://localhost:5001")
    
    print("\n🎯 QUICK START GUIDE:")
    print("-" * 20)
    print("1. Open your web browser")
    print("2. Navigate to http://127.0.0.1:5001")
    print("3. Create a new scan")
    print("4. Enter a target (domain, IP, email, etc.)")
    print("5. Select scan modules")
    print("6. Start scanning!")
    
    print("\n📚 USEFUL SCAN TYPES:")
    print("-" * 20)
    print("• Domain Intelligence: example.com")
    print("• IP Investigation: 192.168.1.1") 
    print("• Email Investigation: user@domain.com")
    print("• Phone Number: +1234567890")
    print("• Company Research: 'Company Name'")
    
    print("\n🛡️  LEGAL NOTICE:")
    print("-" * 15)
    print("⚠️  Only scan targets you own or have permission to investigate!")
    print("⚠️  SpiderFoot is for legitimate OSINT and security research only!")
    
    print("\n🔧 TROUBLESHOOTING:")
    print("-" * 18)
    print("• Port 5001 busy: Edit sfwebui.py and change the port")
    print("• Permission errors: Try running with 'sudo' (not recommended)")
    print("• Module errors: Check internet connection and API keys")
    
    print("=" * 70)

def main():
    """Main setup function"""
    print_header()
    
    # Check system requirements
    if not check_python_version():
        print("\n❌ Setup failed: Python version incompatible")
        sys.exit(1)
    
    if not check_pip():
        print("\n❌ Setup failed: pip not available")
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("\n❌ Setup failed: Could not install dependencies")
        sys.exit(1)
    
    # Create start script
    script_name = create_start_script()
    
    # Test installation
    if test_spiderfoot():
        print("✅ SpiderFoot installation verified!")
    else:
        print("⚠️  Installation may have issues, but continuing...")
    
    # Show usage guide
    print_usage_guide()
    
    print(f"\n🚀 Ready to start! Run: ./{script_name}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n🛑 Setup cancelled by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Setup error: {e}")
        sys.exit(1)