# 🕷️ SpiderFoot Quick Start Guide

## Step 1: Download Setup Script
Copy this setup script to your SpiderFoot directory and run it:

```bash
# Make sure you're in your SpiderFoot directory
cd ~/spiderfoot

# Download the setup script
curl -O https://raw.githubusercontent.com/your-repo/spiderfoot_setup.py

# Or create it manually (copy the Python script from workspace)
```

## Step 2: Easy Automated Setup
Run the automated setup script:

```bash
python3 spiderfoot_setup.py
```

## Step 3: Manual Setup (if automated fails)

### Install Dependencies
```bash
# Install required Python packages
pip3 install -r requirements.txt

# If that fails, try user installation:
pip3 install --user -r requirements.txt

# Or using python module:
python3 -m pip install -r requirements.txt
```

### Key Dependencies that will be installed:
- cherrypy (web framework)
- requests (HTTP library)  
- netaddr (IP address utilities)
- dnspython (DNS toolkit)
- secure (security utilities)
- And many more...

## Step 4: Start SpiderFoot

### Option 1: Web Interface (Recommended)
```bash
python3 sfwebui.py
```

### Option 2: Command Line Interface
```bash
# Show help
python3 sfcli.py -h

# Example scan
python3 sfcli.py -s example.com -t IP,DOMAIN -o csv
```

### Option 3: Scanner Interface  
```bash
python3 sfscan.py -h
```

## Step 5: Access Web Interface

1. Open your web browser
2. Go to: **http://127.0.0.1:5001** or **http://localhost:5001**
3. Create a new scan
4. Enter your target (domain, IP, email, etc.)
5. Select scan modules
6. Start scanning!

## Common Issues & Solutions

### "python: command not found"
- Use `python3` instead of `python`
- Install Python 3: `brew install python3` (macOS)

### "pip: command not found"  
- Use `python3 -m pip` instead of `pip`
- Install pip: Download get-pip.py and run `python3 get-pip.py`

### "Permission denied" errors
- Use `pip3 install --user -r requirements.txt`
- Don't use `sudo` unless absolutely necessary

### "Port 5001 already in use"
- Find another service: `lsof -i :5001`
- Kill the process: `kill -9 <PID>`
- Or edit `sfwebui.py` to use a different port

### Module import errors
- Ensure all dependencies installed: `pip3 list | grep cherrypy`
- Reinstall specific module: `pip3 install --force-reinstall cherrypy`

## Example Scans

### Domain Investigation
- Target: `example.com`
- Modules: DNS, Subdomain, SSL, WHOIS, Social Media

### IP Address Research
- Target: `192.168.1.1`  
- Modules: Port Scan, Banner Grab, Geo Location, Threat Intel

### Email Investigation
- Target: `user@company.com`
- Modules: Breach Check, Social Media, OSINT, Domain Research

### Phone Number Research
- Target: `+1234567890`
- Modules: Carrier Info, Geo Location, Social Media

## Security & Legal Notes

⚠️ **IMPORTANT**: 
- Only scan targets you own or have explicit permission to investigate
- SpiderFoot is for legitimate OSINT and security research only
- Some modules require API keys (configure in Settings)
- Be mindful of rate limits and respectful scanning

## API Keys Setup (Optional but Recommended)

Many modules work better with API keys:

1. Go to Settings → API Keys in SpiderFoot web interface
2. Add keys for services like:
   - VirusTotal
   - Shodan
   - HaveIBeenPwned
   - Social media platforms
   - DNS services

## Advanced Usage

### Custom Module Configuration
- Edit module settings in the web interface
- Enable/disable modules based on your needs
- Set scan depth and timeout values

### Automation & Scripts
- Use `sfcli.py` for automated scanning
- Export results in multiple formats (JSON, CSV, XML)
- Integrate with other security tools

### Database & Results
- Results stored in SQLite database
- Location: `spiderfoot.db`
- Can export and analyze separately

---

**Need Help?** 
- Check SpiderFoot documentation
- Visit the GitHub repository
- Review log files for detailed errors