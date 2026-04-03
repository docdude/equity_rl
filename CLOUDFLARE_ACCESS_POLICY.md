# Cloudflare Access Policy for trade.docdude.org

This document contains the Cloudflare Access policy configuration for the trading dashboard.

## Policy Configuration

### Application Settings
- **Application Name**: Trade Dashboard
- **Domain**: trade.docdude.org
- **Path**: / (entire application)
- **Session Duration**: 24 hours

### Access Policy JSON

```json
{
  "name": "Trade Dashboard Access Policy",
  "decision": "allow",
  "precedence": 1,
  "rules": [
    {
      "name": "Admin Users",
      "require": [
        {
          "email": {
            "email": "admin@docdude.org"
          }
        }
      ]
    },
    {
      "name": "Standard Users", 
      "require": [
        {
          "email": {
            "email": "ed@docdude.org"
          }
        }
      ]
    },
    {
      "name": "View-Only Users",
      "require": [
        {
          "email": {
            "email": "viewer@docdude.org"
          }
        }
      ]
    }
  ]
}
```

## Identity Providers Enabled

- ✅ **PIN Authentication** (One-time PIN)
- ✅ **Google OAuth** (Google Workspace)

## Headers Passed to Application

The following headers will be passed to the Streamlit application:

- `CF-Access-Authenticated-User-Email`: User's email address
- `CF-Access-Authenticated-User`: User ID
- `CF-Access-Cert-OU`: Organization Unit
- `CF-Access-Cert-CN`: Common Name

## Security Settings

- **Session Duration**: 24 hours
- **CORS Allowed Origins**: trade.docdude.org
- **Cookie Settings**: Secure, HttpOnly, SameSite=Strict
- **HSTS**: Enabled (max-age=31536000)

## Application-Level Security

The Streamlit application reads these headers and provides:

- Role-based access control
- Admin vs. standard user permissions
- Session management
- User information display

## Setup Instructions

1. **Create Application in Cloudflare Zero Trust**:
   - Navigate to Access > Applications
   - Click "Add an application" > "Self-hosted"
   - Set domain to `trade.docdude.org`
   - Set path to `/`

2. **Configure Authentication Methods**:
   - Enable "One-time PIN"
   - Enable "Google" (configure OAuth)

3. **Create Access Policy**:
   - Use the JSON configuration above
   - Add the three user emails

4. **Test Access**:
   - Visit https://trade.docdude.org
   - Authenticate with PIN or Google
   - Verify user information appears in dashboard

## Troubleshooting

### User Cannot Access
- Verify email is in the access policy
- Check authentication method is working
- Review Cloudflare Access logs

### Headers Not Received
- Verify tunnel is properly configured
- Check docker-compose environment variables
- Review application logs for header parsing

### Session Issues
- Adjust session duration if needed
- Clear browser cookies
- Check CORS settings