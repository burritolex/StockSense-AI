"""Professional HTML and plain-text email templates for StockSense AI."""

from __future__ import annotations

import html


def build_verification_email(verification_url: str, expire_minutes: int) -> tuple[str, str, str]:
    """Return (subject, plain_text_body, html_body) for account email verification."""
    safe_url = html.escape(verification_url, quote=True)
    subject = "Verify your StockSense AI email address"

    plain_body = (
        "Welcome to StockSense AI.\n\n"
        "Please verify your email address by opening the link below:\n"
        f"{verification_url}\n\n"
        f"This link expires in {expire_minutes} minutes and can only be used once.\n"
        "If you did not create a StockSense AI account, you can safely ignore this email.\n"
    )

    html_body = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(subject)}</title>
</head>
<body style="margin:0;padding:0;background-color:#0B1220;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#E2E8F0;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color:#0B1220;padding:32px 16px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:560px;background-color:#111B2E;border:1px solid #1E293B;border-radius:12px;overflow:hidden;">
          <tr>
            <td style="padding:28px 32px;border-bottom:1px solid #1E293B;background:linear-gradient(135deg,#0F172A 0%,#13203A 100%);">
              <div style="font-size:20px;font-weight:700;letter-spacing:-0.02em;color:#F8FAFC;">
                StockSense <span style="color:#10B981;">AI</span>
              </div>
              <div style="font-size:12px;color:#94A3B8;margin-top:4px;letter-spacing:0.06em;text-transform:uppercase;">
                Account Security &amp; Verification
              </div>
            </td>
          </tr>
          <tr>
            <td style="padding:32px;">
              <h1 style="margin:0 0 16px;font-size:22px;font-weight:600;color:#F8FAFC;">
                Verify your email address
              </h1>
              <p style="margin:0 0 20px;font-size:15px;line-height:1.6;color:#CBD5E1;">
                Thank you for registering with StockSense AI. Confirm your email address to activate your account and access your workspace.
              </p>
              <table role="presentation" cellspacing="0" cellpadding="0" style="margin:24px 0;">
                <tr>
                  <td style="border-radius:8px;background-color:#3B82F6;">
                    <a href="{safe_url}" target="_blank" rel="noopener noreferrer"
                       style="display:inline-block;padding:13px 26px;font-size:15px;font-weight:600;color:#FFFFFF;text-decoration:none;border-radius:8px;">
                      Verify Email Address
                    </a>
                  </td>
                </tr>
              </table>
              <p style="margin:0 0 12px;font-size:13px;line-height:1.6;color:#94A3B8;">
                This verification link expires in <strong style="color:#E2E8F0;">{expire_minutes} minutes</strong> and can only be used once.
              </p>
              <p style="margin:0 0 16px;font-size:13px;line-height:1.6;color:#94A3B8;">
                If the button does not work, copy and paste this link into your browser:
              </p>
              <p style="margin:0;padding:12px;background-color:#0B1220;border:1px solid #1E293B;border-radius:6px;font-size:12px;word-break:break-all;color:#60A5FA;">
                {safe_url}
              </p>
            </td>
          </tr>
          <tr>
            <td style="padding:20px 32px;border-top:1px solid #1E293B;font-size:12px;line-height:1.5;color:#64748B;">
              If you did not create a StockSense AI account, you can safely ignore this message.
            </td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</body>
</html>"""

    return subject, plain_body, html_body


def build_password_reset_email(reset_url: str, expire_minutes: int) -> tuple[str, str, str]:
    """Return (subject, plain_text_body, html_body) for password recovery."""
    safe_url = html.escape(reset_url, quote=True)
    subject = "Reset your StockSense AI password"

    plain_body = (
        "StockSense AI Password Recovery\n\n"
        "We received a request to reset the password for your StockSense AI account.\n"
        "Open the link below to set a new password:\n"
        f"{reset_url}\n\n"
        f"This link expires in {expire_minutes} minutes and can only be used once.\n"
        "If you did not request a password reset, you can safely ignore this email.\n"
    )

    html_body = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(subject)}</title>
</head>
<body style="margin:0;padding:0;background-color:#0B1220;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#E2E8F0;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color:#0B1220;padding:32px 16px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:560px;background-color:#111B2E;border:1px solid #1E293B;border-radius:12px;overflow:hidden;">
          <tr>
            <td style="padding:28px 32px;border-bottom:1px solid #1E293B;background:linear-gradient(135deg,#0F172A 0%,#13203A 100%);">
              <div style="font-size:20px;font-weight:700;letter-spacing:-0.02em;color:#F8FAFC;">
                StockSense <span style="color:#10B981;">AI</span>
              </div>
              <div style="font-size:12px;color:#94A3B8;margin-top:4px;letter-spacing:0.06em;text-transform:uppercase;">
                Password Recovery
              </div>
            </td>
          </tr>
          <tr>
            <td style="padding:32px;">
              <h1 style="margin:0 0 16px;font-size:22px;font-weight:600;color:#F8FAFC;">
                Reset your password
              </h1>
              <p style="margin:0 0 20px;font-size:15px;line-height:1.6;color:#CBD5E1;">
                We received a request to reset your StockSense AI password. Use the button below to choose a new password.
              </p>
              <table role="presentation" cellspacing="0" cellpadding="0" style="margin:24px 0;">
                <tr>
                  <td style="border-radius:8px;background-color:#3B82F6;">
                    <a href="{safe_url}" target="_blank" rel="noopener noreferrer"
                       style="display:inline-block;padding:13px 26px;font-size:15px;font-weight:600;color:#FFFFFF;text-decoration:none;border-radius:8px;">
                      Reset Password
                    </a>
                  </td>
                </tr>
              </table>
              <p style="margin:0 0 12px;font-size:13px;line-height:1.6;color:#94A3B8;">
                This reset link expires in <strong style="color:#E2E8F0;">{expire_minutes} minutes</strong> and can only be used once. All active sessions will be revoked once your password is updated.
              </p>
              <p style="margin:0 0 16px;font-size:13px;line-height:1.6;color:#94A3B8;">
                If the button does not work, copy and paste this link into your browser:
              </p>
              <p style="margin:0;padding:12px;background-color:#0B1220;border:1px solid #1E293B;border-radius:6px;font-size:12px;word-break:break-all;color:#60A5FA;">
                {safe_url}
              </p>
            </td>
          </tr>
          <tr>
            <td style="padding:20px 32px;border-top:1px solid #1E293B;font-size:12px;line-height:1.5;color:#64748B;">
              If you did not request a password reset, no changes have been made to your account.
            </td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</body>
</html>"""

    return subject, plain_body, html_body
