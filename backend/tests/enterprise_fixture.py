"""Synthetic policies only; no actual enterprise data."""
import fitz

POLICIES = [
    ("Annual leave", "Employees receive 25 paid annual leave days per calendar year. Vacation requests must be approved by the employee's manager."),
    ("Remote work", "Employees may work from home up to three days per week with manager approval. Team members must be available during core hours from 10 AM to 3 PM."),
    ("IT security", "Multi-factor authentication is mandatory for all corporate accounts. Employees must use a password manager and report suspected phishing to IT immediately."),
    ("Employee onboarding", "During their first week, new employees must complete security training, submit payroll forms, and attend an orientation meeting with Human Resources."),
    ("Expense reimbursement", "Expense claims must be submitted within 30 days of the purchase. Employees must attach itemized receipts and obtain manager approval for reimbursement."),
]
QUESTIONS = [
    ("How many annual leave days do employees receive?", 1),
    ("How many vacation days do employees receive?", 1),
    ("What is the remote work policy?", 2),
    ("Can employees work from home?", 2),
    ("Is multi-factor authentication required?", 3),
    ("Do staff need a second verification step to sign into company accounts?", 3),
    ("What should new employees complete during their first week?", 4),
    ("Which tasks must a new hire finish in their initial week?", 4),
    ("When must expense claims be submitted?", 5),
    ("How long do I have to request repayment for a business purchase?", 5),
    ("What is the orbital period of Neptune?", None),
]


def write_policy_pdf(path):
    with fitz.open() as doc:
        for title, text in POLICIES:
            page = doc.new_page()
            page.insert_textbox(fitz.Rect(50, 50, 550, 750), title + "\n" + text, fontsize=12)
        doc.save(path)
