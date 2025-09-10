import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import base64
from googleapiclient.discovery import build
from google_auth_oauthlib.flow import InstalledAppFlow
import os


# 1. LOAD MODEL & VECTORIZER

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


# 2. GMAIL AUTHENTICATION

SCOPES = ['https://www.googleapis.com/auth/gmail.modify']

def gmail_authenticate():
    flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
    creds = flow.run_local_server(port=0)
    return build('gmail', 'v1', credentials=creds)

service = gmail_authenticate()


# 3. FETCH EMAILS

def get_unread_emails(service, max_results=10):
    results = service.users().messages().list(
        userId='me', labelIds=['INBOX'], q="is:unread", maxResults=max_results
    ).execute()
    messages = results.get('messages', [])
    emails = []
    for msg in messages:
        txt = service.users().messages().get(userId='me', id=msg['id']).execute()
        payload = txt['payload']
        headers = payload.get("headers")
        subject = ""
        for d in headers:
            if d['name'] == 'Subject':
                subject = d['value']
                break
        body = ""
        parts = payload.get("parts")
        if parts:
            try:
                data = parts[0]['body']['data']
                body = base64.urlsafe_b64decode(data).decode('utf-8')
            except Exception:
                pass
        emails.append((msg['id'], subject + " " + body))
    return emails


# 4. CLASSIFY EMAILS

def classify_emails(emails):
    spam_list = []
    not_spam_list = []

    for msg_id, text in emails:
        features = vectorizer.transform([text])
        prediction = model.predict(features)[0]
        if prediction == 1:
            spam_list.append((msg_id, text))
        else:
            not_spam_list.append((msg_id, text))
    return spam_list, not_spam_list


# 5. GUI APP

class SpamApp:
    def __init__(self, root):
        self.root = root
        self.root.title("📧 Gmail Spam Detector")
        self.root.geometry("900x600")

        # Frames
        frame_top = tk.Frame(root, pady=10)
        frame_top.pack()

        self.btn_fetch = ttk.Button(frame_top, text="Fetch Emails", command=self.load_emails)
        self.btn_fetch.pack()

        frame_main = tk.Frame(root)
        frame_main.pack(fill="both", expand=True)

        # Spam Section
        spam_frame = tk.LabelFrame(frame_main, text="🚨 Spam Emails", padx=10, pady=10)
        spam_frame.pack(side="left", fill="both", expand=True)

        self.spam_listbox = tk.Listbox(spam_frame, width=50, height=25, bg="#ffe6e6", fg="red")
        self.spam_listbox.pack(fill="both", expand=True)

        # Not Spam Section
        notspam_frame = tk.LabelFrame(frame_main, text="✅ Not Spam Emails", padx=10, pady=10)
        notspam_frame.pack(side="right", fill="both", expand=True)

        self.notspam_listbox = tk.Listbox(notspam_frame, width=50, height=25, bg="#e6ffe6", fg="green")
        self.notspam_listbox.pack(fill="both", expand=True)

    def load_emails(self):
        self.spam_listbox.delete(0, tk.END)
        self.notspam_listbox.delete(0, tk.END)

        try:
            emails = get_unread_emails(service, max_results=10)
            spam_emails, notspam_emails = classify_emails(emails)

            # Show Spam Emails with Serial Number
            for i, (_, text) in enumerate(spam_emails, start=1):
                self.spam_listbox.insert(tk.END, f"{i}. {text[:80]}...")

            # Show Not Spam Emails with Serial Number
            for i, (_, text) in enumerate(notspam_emails, start=1):
                self.notspam_listbox.insert(tk.END, f"{i}. {text[:80]}...")

            messagebox.showinfo("Done", f"Fetched {len(emails)} emails.")

        except Exception as e:
            messagebox.showerror("Error", str(e))


# 6. RUN APP

if __name__ == "__main__":
    root = tk.Tk()
    app = SpamApp(root)
    root.mainloop()
