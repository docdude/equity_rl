"""
Cloudflare Access integration for Streamlit.
Extracts user information from Cloudflare headers.
"""

import streamlit as st
import os


def get_cloudflare_user_info():
    """Extract user information from Cloudflare Access headers."""
    user_info = {}
    
    # Cloudflare Access headers
    headers_map = {
        'cf-access-authenticated-user-email': 'email',
        'cf-access-authenticated-user': 'user_id', 
        'cf-access-cert-ou': 'organization',
        'cf-access-cert-cn': 'common_name'
    }
    
    # Check if running behind Cloudflare Access
    for header, key in headers_map.items():
        # Streamlit doesn't directly expose headers, but we can check env vars
        # or use experimental headers API
        value = os.environ.get(header.upper().replace('-', '_'))
        if value:
            user_info[key] = value
    
    return user_info


def show_user_info():
    """Display user information if available."""
    user_info = get_cloudflare_user_info()
    
    # Check if we're behind Cloudflare Access by looking for common headers
    # These might be passed as environment variables or in a different way
    cf_ray = os.environ.get('CF_RAY') or os.environ.get('HTTP_CF_RAY')
    cf_ipcountry = os.environ.get('CF_IPCOUNTRY') or os.environ.get('HTTP_CF_IPCOUNTRY')
    
    with st.sidebar:
        st.markdown("---")
        st.subheader("� Security Status")
        
        if user_info or cf_ray:
            st.success("✅ Authenticated via Cloudflare")
            
            if 'email' in user_info:
                st.text(f"� {user_info['email']}")
            
            if 'organization' in user_info:
                st.text(f"🏢 {user_info['organization']}")
                
            if cf_ipcountry:
                st.text(f"🌍 Country: {cf_ipcountry}")
                
            st.caption("🔒 *Protected by Cloudflare Access*")
        else:
            # Show when running locally or without Cloudflare
            st.info("🔧 Local Development Mode")
            st.caption("Access control handled by Cloudflare in production")
    
    return user_info


def check_cloudflare_headers():
    """Debug function to check available headers."""
    st.write("**Environment Variables (CF-related):**")
    cf_vars = {k: v for k, v in os.environ.items() if 'CF_' in k or 'CLOUDFLARE' in k}
    
    if cf_vars:
        for key, value in cf_vars.items():
            st.code(f"{key}: {value}")
    else:
        st.info("No Cloudflare environment variables found")


def require_authentication():
    """
    Placeholder for authentication check.
    In production, Cloudflare Access handles this.
    """
    # This is handled by Cloudflare Access, so we just show info
    user_info = get_cloudflare_user_info()
    
    if not user_info and not os.environ.get('STREAMLIT_DEBUG'):
        st.warning("""
        🔒 **Authentication Required**
        
        This application is protected by Cloudflare Access.
        Please ensure you're accessing through the correct domain.
        """)
        st.stop()
    
    return user_info


def is_admin_user():
    """
    Check if current user has admin privileges.
    
    Returns:
        bool: True if user is admin, False otherwise
    """
    # Get user info
    user_info = get_cloudflare_user_info()
    
    # Check for admin bypass (local development)
    admin_bypass = os.environ.get('STREAMLIT_ADMIN_BYPASS', 'false').lower()
    if admin_bypass == 'true':
        return True
    
    # Check admin email list (can be set via environment variable)
    admin_emails = os.environ.get('ADMIN_EMAILS', '').split(',')
    admin_emails = [email.strip() for email in admin_emails if email.strip()]
    
    if user_info.get('email') in admin_emails:
        return True
    
    # Check for specific admin environment variable (for single admin setup)
    if user_info.get('email') == os.environ.get('ADMIN_EMAIL', ''):
        return True
    
    # Check organization-based admin (if using CF org structure)
    admin_orgs = os.environ.get('ADMIN_ORGANIZATIONS', '').split(',')
    admin_orgs = [org.strip() for org in admin_orgs if org.strip()]
    
    if user_info.get('organization') in admin_orgs:
        return True
    
    return False


def require_admin_access(show_error=True):
    """
    Check admin access and show error if not authorized.
    
    Args:
        show_error (bool): Whether to show error message for non-admin users
    
    Returns:
        bool: True if user is admin, False otherwise
    """
    if not is_admin_user():
        if show_error:
            st.error("""
            🔒 **Administrator Access Required**
            
            This section is restricted to system administrators only.
            Contact your system administrator for access.
            """)
        return False
    
    return True


def show_admin_status():
    """Display admin status in sidebar."""
    with st.sidebar:
        if is_admin_user():
            st.success("Administrator")
            st.caption("Full system access enabled")
        else:
            st.info("Standard User")
            st.caption("Limited access mode")
