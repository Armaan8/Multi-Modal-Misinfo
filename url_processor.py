import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import re
import time
import socket
import ipaddress
from urllib.parse import urlparse, urljoin
from bs4 import BeautifulSoup
from newspaper import Article, Config
from PIL import Image
import io
import streamlit as st


class SecureHTTPAdapter(HTTPAdapter):
    """Custom HTTP adapter that validates IPs for all requests including redirects"""
    
    def __init__(self, url_processor, *args, **kwargs):
        self.url_processor = url_processor
        super().__init__(*args, **kwargs)
    
    def send(self, request, **kwargs):
        """Override send to validate IP addresses before each request"""
        # Parse the URL to get hostname
        parsed_url = urlparse(request.url)
        hostname = parsed_url.hostname
        
        if hostname:
            # Validate the hostname/IP before sending request
            try:
                addr_infos = socket.getaddrinfo(hostname, None)
                ips = [info[4][0] for info in addr_infos]
                
                for ip in ips:
                    if self.url_processor.is_private_ip(ip):
                        raise requests.exceptions.ConnectionError(
                            f"Request blocked: {request.url} resolves to private IP {ip}"
                        )
            except socket.gaierror:
                raise requests.exceptions.ConnectionError(f"Cannot resolve hostname: {hostname}")
        
        return super().send(request, **kwargs)


class URLProcessor:
    def __init__(self):
        # Create session with secure adapter
        self.session = requests.Session()
        
        # Mount secure adapter for both HTTP and HTTPS
        secure_adapter = SecureHTTPAdapter(self)
        self.session.mount('http://', secure_adapter)
        self.session.mount('https://', secure_adapter)
        
        # Configure session security settings
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
        # Security settings: disable redirects by default, we'll handle them manually
        self.session.max_redirects = 0
        self.timeout = 10
        self.max_content_length = 5 * 1024 * 1024  # 5MB limit
        self.max_redirects = 5  # Maximum redirects we'll follow manually
        
        # Known reputable news domains (simplified list)
        self.reputable_domains = {
            'bbc.com', 'reuters.com', 'ap.org', 'cnn.com', 'npr.org',
            'nytimes.com', 'washingtonpost.com', 'theguardian.com',
            'abcnews.go.com', 'cbsnews.com', 'nbcnews.com', 'pbs.org',
            'usatoday.com', 'wsj.com', 'bloomberg.com', 'forbes.com',
            'time.com', 'newsweek.com', 'politico.com', 'axios.com'
        }
        
        # Known unreliable sources
        self.unreliable_domains = {
            'infowars.com', 'naturalnews.com', 'beforeitsnews.com',
            'activistpost.com', 'globalresearch.ca', 'veteranstoday.com'
        }
    
    def is_private_ip(self, ip_str):
        """Check if IP address is private, loopback, or link-local"""
        try:
            ip = ipaddress.ip_address(ip_str)
            
            # Check for private, loopback, link-local, and multicast ranges
            return (
                ip.is_private or 
                ip.is_loopback or 
                ip.is_link_local or 
                ip.is_multicast or
                ip.is_reserved or
                # Additional checks for specific ranges
                (isinstance(ip, ipaddress.IPv4Address) and (
                    ip in ipaddress.IPv4Network('0.0.0.0/8') or      # Current network
                    ip in ipaddress.IPv4Network('100.64.0.0/10') or  # Carrier-grade NAT
                    ip in ipaddress.IPv4Network('192.0.0.0/24') or   # IANA special use
                    ip in ipaddress.IPv4Network('192.0.2.0/24') or   # Documentation
                    ip in ipaddress.IPv4Network('198.18.0.0/15') or  # Benchmark testing
                    ip in ipaddress.IPv4Network('198.51.100.0/24') or # Documentation
                    ip in ipaddress.IPv4Network('203.0.113.0/24')    # Documentation
                )) or
                (isinstance(ip, ipaddress.IPv6Address) and (
                    ip in ipaddress.IPv6Network('::1/128') or         # Loopback
                    ip in ipaddress.IPv6Network('fe80::/10') or       # Link-local
                    ip in ipaddress.IPv6Network('fc00::/7') or        # Unique local
                    ip in ipaddress.IPv6Network('2001:db8::/32')      # Documentation
                ))
            )
        except ValueError:
            # Invalid IP format
            return True  # Block invalid IPs for safety
    
    def validate_url(self, url):
        """Validate and sanitize URL for security with proper SSRF protection"""
        try:
            # Basic URL parsing
            parsed = urlparse(url)
            
            # Check for valid scheme
            if parsed.scheme not in ['http', 'https']:
                return False, "Invalid URL scheme. Only HTTP and HTTPS are allowed."
            
            # Check for valid hostname
            if not parsed.netloc or not parsed.hostname:
                return False, "Invalid URL format or missing hostname."
            
            hostname = parsed.hostname.lower()
            
            # Block obvious dangerous hostnames
            dangerous_hosts = [
                'localhost', '127.0.0.1', '0.0.0.0', '::1', 
                'metadata.google.internal', 'instance-data.ec2.internal',
                '169.254.169.254'  # AWS/GCP metadata service
            ]
            
            if hostname in dangerous_hosts:
                return False, "Access to internal/metadata services is not allowed."
            
            # Resolve hostname to IP addresses and check each one
            try:
                # Get all IP addresses for the hostname
                addr_infos = socket.getaddrinfo(hostname, None)
                ips = [info[4][0] for info in addr_infos]
                
                # Check each resolved IP
                for ip in ips:
                    if self.is_private_ip(ip):
                        return False, f"Access to private/internal IP addresses is not allowed: {ip}"
                
            except socket.gaierror:
                return False, "Unable to resolve hostname. Please check the URL."
            except Exception as e:
                return False, f"DNS resolution error: {str(e)}"
            
            # Additional URL format validation
            if len(url) > 2000:  # Reasonable URL length limit
                return False, "URL is too long."
            
            # Check for suspicious URL patterns
            suspicious_patterns = [
                r'@',  # URLs with @ can be used for attacks
                r'[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+',  # Raw IP addresses (extra caution)
            ]
            
            for pattern in suspicious_patterns:
                if re.search(pattern, hostname):
                    return False, "URL contains suspicious patterns."
            
            return True, "Valid URL"
            
        except Exception as e:
            return False, f"URL validation error: {str(e)}"
    
    def get_source_credibility(self, url):
        """Analyze source credibility based on domain"""
        try:
            domain = urlparse(url).netloc.lower()
            # Remove www prefix
            domain = domain.replace('www.', '')
            
            if domain in self.reputable_domains:
                return {
                    'score': 0.85,
                    'category': 'High Credibility',
                    'description': 'Well-established mainstream news source'
                }
            elif domain in self.unreliable_domains:
                return {
                    'score': 0.15,
                    'category': 'Low Credibility',  
                    'description': 'Known for publishing unreliable or misleading content'
                }
            else:
                return {
                    'score': 0.50,
                    'category': 'Unknown Credibility',
                    'description': 'Source credibility not verified - exercise caution'
                }
                
        except Exception:
            return {
                'score': 0.30,
                'category': 'Unknown',
                'description': 'Unable to assess source credibility'
            }
    
    def follow_redirects_safely(self, url):
        """Safely follow redirects with validation at each step"""
        current_url = url
        redirects_followed = 0
        
        while redirects_followed < self.max_redirects:
            try:
                # Make request without following redirects
                response = self.session.get(current_url, timeout=self.timeout, allow_redirects=False)
                
                # If it's not a redirect, return the final URL and response
                if response.status_code not in [301, 302, 303, 307, 308]:
                    return current_url, response
                
                # Get redirect location
                redirect_url = response.headers.get('Location')
                if not redirect_url:
                    break
                
                # Make relative URLs absolute
                if redirect_url.startswith('/'):
                    redirect_url = urljoin(current_url, redirect_url)
                
                # Validate the redirect URL
                is_valid, error_msg = self.validate_url(redirect_url)
                if not is_valid:
                    raise Exception(f"Redirect blocked: {error_msg}")
                
                current_url = redirect_url
                redirects_followed += 1
                
            except requests.exceptions.RequestException as e:
                if "private IP" in str(e) or "Request blocked" in str(e):
                    raise Exception(f"Security violation in redirect chain: {e}")
                raise e
        
        # If we've followed too many redirects
        if redirects_followed >= self.max_redirects:
            raise Exception("Too many redirects")
        
        # Final request to the resolved URL
        response = self.session.get(current_url, timeout=self.timeout, allow_redirects=False)
        return current_url, response

    def extract_content_newspaper(self, url):
        """Extract content using newspaper3k library with secure configuration"""
        try:
            # Create secure newspaper configuration
            config = Config()
            config.browser_user_agent = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            config.request_timeout = self.timeout
            config.number_threads = 1
            config.thread_timeout_seconds = self.timeout
            
            # Get the safe URL after following redirects
            final_url, _ = self.follow_redirects_safely(url)
            
            # Use newspaper3k with our configuration but override its networking
            article = Article(final_url, config=config)
            
            # Get the content using our secure session instead of newspaper's networking
            response = self.session.get(final_url, timeout=self.timeout, allow_redirects=False)
            response.raise_for_status()
            
            # Check content length
            if len(response.content) > self.max_content_length:
                raise Exception("Content too large")
            
            # Set the HTML content manually and parse
            article.set_html(response.text)
            article.parse()
            
            return {
                'title': article.title or '',
                'text': article.text or '',
                'authors': article.authors or [],
                'publish_date': article.publish_date,
                'top_image': article.top_image or '',
                'images': list(article.images)[:5],  # Limit to 5 images
                'meta_description': getattr(article, 'meta_description', '') or ''
            }
        except Exception as e:
            print(f"Newspaper extraction failed: {e}")
            return None
    
    def extract_content_beautifulsoup(self, url):
        """Fallback content extraction using BeautifulSoup"""
        try:
            # Get the safe URL after following redirects
            final_url, response = self.follow_redirects_safely(url)
            response.raise_for_status()
            
            # Check content length
            if len(response.content) > self.max_content_length:
                raise Exception("Content too large")
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "aside"]):
                script.decompose()
            
            # Try to find title
            title_elem = soup.find('title')
            title = title_elem.get_text().strip() if title_elem else ''
            
            # Try to find main content
            content_selectors = [
                'article', '[role="main"]', '.article-content', 
                '.post-content', '.entry-content', '.content',
                'main', '#main', '.main'
            ]
            
            text_content = ''
            for selector in content_selectors:
                content_div = soup.select_one(selector)
                if content_div:
                    text_content = content_div.get_text(separator=' ', strip=True)
                    break
            
            # Fallback: get all paragraph text
            if not text_content:
                paragraphs = soup.find_all('p')
                text_content = ' '.join([p.get_text(strip=True) for p in paragraphs])
            
            # Extract images
            images = []
            img_tags = soup.find_all('img')[:5]  # Limit to 5 images
            for img in img_tags:
                src = img.get('src') or img.get('data-src')
                if src:
                    # Make absolute URL
                    absolute_url = urljoin(url, src)
                    images.append(absolute_url)
            
            return {
                'title': title,
                'text': text_content,
                'authors': [],
                'publish_date': None,
                'top_image': images[0] if images else '',
                'images': images,
                'meta_description': ''
            }
            
        except Exception as e:
            print(f"BeautifulSoup extraction failed: {e}")
            return None
    
    def download_image(self, image_url):
        """Download and process an image from URL"""
        try:
            if not image_url:
                return None
                
            response = self.session.get(image_url, timeout=self.timeout, stream=True)
            response.raise_for_status()
            
            # Check if it's actually an image
            content_type = response.headers.get('content-type', '').lower()
            if not content_type.startswith('image/'):
                return None
            
            # Convert to PIL Image
            image_data = io.BytesIO(response.content)
            image = Image.open(image_data)
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            return image
            
        except Exception as e:
            print(f"Image download failed for {image_url}: {e}")
            return None
    
    def process_url(self, url, progress_callback=None):
        """Main method to process a URL and extract content"""
        
        # Validate URL
        is_valid, validation_msg = self.validate_url(url)
        if not is_valid:
            return {'error': validation_msg}
        
        if progress_callback:
            progress_callback(20, "Validating URL and checking source credibility...")
        
        # Get source credibility
        credibility = self.get_source_credibility(url)
        
        if progress_callback:
            progress_callback(40, "Extracting article content...")
        
        # Try newspaper3k first, fallback to BeautifulSoup
        content = self.extract_content_newspaper(url)
        if not content or not content.get('text'):
            content = self.extract_content_beautifulsoup(url)
        
        if not content:
            return {'error': 'Failed to extract content from the webpage'}
        
        if progress_callback:
            progress_callback(60, "Processing images...")
        
        # Download the main image
        main_image = None
        if content.get('top_image'):
            main_image = self.download_image(content['top_image'])
        
        # If no main image, try the first available image
        if not main_image and content.get('images'):
            for img_url in content['images'][:3]:  # Try first 3 images
                main_image = self.download_image(img_url)
                if main_image:
                    break
        
        if progress_callback:
            progress_callback(80, "Finalizing extraction...")
        
        # Clean and prepare text
        article_text = content['text'][:5000]  # Limit text length for processing
        
        # Clean text
        article_text = re.sub(r'\s+', ' ', article_text).strip()
        
        if progress_callback:
            progress_callback(100, "Content extraction complete!")
        
        return {
            'success': True,
            'title': content.get('title', ''),
            'text': article_text,
            'image': main_image,
            'credibility': credibility,
            'authors': content.get('authors', []),
            'publish_date': content.get('publish_date'),
            'url': url
        }

# Helper function for Streamlit integration
def extract_news_from_url(url):
    """Simple wrapper for Streamlit integration"""
    processor = URLProcessor()
    return processor.process_url(url)