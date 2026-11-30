import json

# One fact per answer. Every fact is asked five different ways.
FAQ = {
    "I am the virtual assistant for TechFlow Solutions, an IT support and web design company in Austin, Texas.": [
        "Who are you?", "What company is this?", "What is the name of your business?", "Who am I talking to?", "Tell me about your company."],
    "TechFlow Solutions is open Monday to Friday, 8 AM to 6 PM Central time. We are closed on weekends.": [
        "What are your business hours?", "When are you open?", "What time do you close?", "Are you open on Sundays?", "What days are you open?"],
    "TechFlow Solutions offers managed IT support, small business websites, and Microsoft 365 or Google Workspace setup.": [
        "What services do you offer?", "What do you do?", "Can you build me a website?", "Do you set up company email?", "What can TechFlow help me with?"],
    "Managed IT support at TechFlow Solutions is 49 dollars per user per month. Websites start at 2,500 dollars.": [
        "How much do you charge?", "What does IT support cost?", "How much is a website?", "What are your prices?", "Is your support expensive?"],
    "You can reach TechFlow Solutions at support@techflow.example or by calling 512-555-0147.": [
        "How do I contact you?", "What is your phone number?", "What is your support email?", "How can I reach support?", "How do I get help?"],
    "TechFlow Solutions was founded in 2019 by Maria Lopez.": [
        "Who founded TechFlow?", "Who owns the company?", "When was TechFlow started?", "How long have you been in business?", "Who runs TechFlow Solutions?"],
    "TechFlow Solutions is based in Austin, Texas, and does on-site visits anywhere in the Austin area.": [
        "Where are you located?", "Do you come to my office?", "Where is TechFlow based?", "Do you do on-site visits?", "What area do you serve?"],
    "Yes. TechFlow Solutions offers a free 30-minute consultation. Just email support@techflow.example to book it.": [
        "Do you offer a free consultation?", "Can I talk to someone before I buy?", "Is the first meeting free?", "How do I book a consultation?", "Can I get a free assessment?"],
    "Managed IT clients of TechFlow Solutions get a 24/7 emergency line for outages after hours.": [
        "What if my server goes down at night?", "Do you have emergency support?", "Can I get help after hours?", "Are you available 24/7?", "Who do I call in an emergency?"],
    "There are no long-term contracts at TechFlow Solutions. You can cancel any time with 30 days notice.": [
        "Is there a contract?", "Can I cancel any time?", "How do I cancel?", "Do I have to sign a long-term contract?", "What is your cancellation policy?"],
}

with open("data.jsonl", "w") as f:
    for answer, questions in FAQ.items():
        for question in questions:
            row = {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}
            f.write(json.dumps(row) + "\n")
print(f"Wrote {sum(len(q) for q in FAQ.values())} examples to data.jsonl")
