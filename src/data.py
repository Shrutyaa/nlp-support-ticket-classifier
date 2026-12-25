"""Deterministic synthetic support-ticket generation.

All tickets are synthetic and generated from templates in this file.
They do not come from real customers or any real support system.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

CLASSES = ["billing", "technical", "account", "delivery", "feedback"]

MIXED_INTENT_PROB = 0.18  # chance a ticket also contains a second request
WORD_DROPOUT_PROB = 0.18  # chance each word is dropped, mimicking messy text

# Class templates use {slot} placeholders filled from the lists below.
# A small number of shared words (help, please, issue, problem, today)
# appear across classes, and a few templates are deliberately less
# distinctive, so the task is realistic rather than perfectly separable.
TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "I was charged twice for my {plan} subscription this month, please refund the duplicate payment",
        "Why has my invoice increased? The bill shows a higher amount than last month",
        "My payment failed but the money left my bank account, can you check the transaction",
        "Please send a copy of my receipt for the {month} payment",
        "I need to update my card details before the next billing date",
        "There is an unexpected charge on my statement that I do not recognise",
        "Can I get a refund for the unused part of my annual plan",
        "The discount code was not applied to my invoice total",
        "My direct debit was taken on the wrong date this month",
        "Please explain the tax amount shown on my latest bill",
        "I cancelled but I was still charged, please reverse the payment",
        "How do I change from monthly billing to annual billing",
    ],
    "technical": [
        "The app crashes every time I open the {feature} screen on my phone",
        "I keep getting an error message when I try to upload a file",
        "The website is very slow and pages time out after a few seconds",
        "Since the update the {feature} button does not work at all",
        "My screen freezes and then the application closes without warning",
        "The export function produces a blank file with no data in it",
        "I cannot connect to the server, it says connection failed",
        "Images are not loading properly, I only see broken icons",
        "The search results are wrong and do not match my keywords",
        "There is a bug in the {feature} report, the totals are incorrect",
        "The software will not install on my laptop, setup stops halfway",
        "Notifications stopped working after I upgraded the app version",
    ],
    "account": [
        "I forgot my password and the reset link has expired",
        "How do I change the email address on my account",
        "My account is locked after too many login attempts, please unlock it",
        "I need to update my profile name and phone number",
        "Can I add another user to my team account with admin access",
        "I want to close my account and delete all my personal data",
        "The verification code never arrives when I try to sign in",
        "Please change my username, the current one has a spelling mistake",
        "How do I enable two factor authentication for extra security",
        "I cannot access my account because my email address changed",
        "Please merge my two accounts into one single account",
        "Where can I see my account settings and privacy options",
    ],
    "delivery": [
        "My parcel has not arrived yet and the tracking has not updated",
        "The courier delivered my package to the wrong address",
        "When will my order be dispatched, I placed it three days ago",
        "The delivery driver left the parcel outside in the rain",
        "My package arrived damaged, the box was crushed and torn",
        "Can I change the delivery address before the parcel is sent",
        "The tracking number you sent does not work on the courier website",
        "I missed the delivery today, how do I rearrange a new slot",
        "Only half of my order arrived, the second box is missing",
        "The parcel was marked delivered but I have not received anything",
        "How long does standard shipping take to my postcode area",
        "Please check where my shipment is, it is two days late",
    ],
    "feedback": [
        "I just wanted to say the new {feature} design looks great, well done",
        "Your support team was very helpful and polite, thank you so much",
        "It would be nice if you added a dark mode option in future",
        "I love how easy the {feature} page is to use now",
        "A suggestion: please add the option to export reports as PDF",
        "The service has improved a lot this year, keep up the good work",
        "I am disappointed with the recent changes, the old layout was better",
        "Great experience overall, the staff answered all my questions",
        "Please consider adding more languages to the mobile application",
        "The new update is confusing and hard to navigate, not happy",
        "Thank you for the quick response, excellent customer service",
        "I would recommend your company to friends, very satisfied customer",
    ],
}

# Ambiguous messages where the wording overlaps another topic. The label
# follows the main intent, as a human triage agent would read it.
TEMPLATES["billing"] += [
    "Something looks wrong on my account this month, can you check it please",
    "I am unhappy about the amount taken from me, this needs sorting out",
    "Why was money taken again, I already sorted this last week",
    "There is a problem with what I was asked to pay for my account",
]
TEMPLATES["technical"] += [
    "I cannot use my account properly today, it is just not working",
    "Something is broken and I cannot finish what I was doing",
    "It stopped working again after I signed in this morning",
    "The page will not do what it is supposed to do, please fix it",
]
TEMPLATES["account"] += [
    "I need help getting back into my account after paying",
    "Please check my details, something on my profile looks wrong",
    "I cannot get access and I need to change my details",
    "My sign in details are not being accepted any more",
]
TEMPLATES["delivery"] += [
    "I am unhappy, my order still has not come and nobody has replied",
    "It still has not arrived, this service is really disappointing",
    "I paid for this days ago and I am still waiting for it",
    "Nobody can tell me where my order is, please look into it",
]
TEMPLATES["feedback"] += [
    "I am not happy with the delivery service I received this week",
    "The payment process was confusing and took far too long",
    "Signing in was frustrating, the whole experience needs improving",
    "The app experience was poor and I expected much better",
]

SLOTS = {
    "plan": ["premium", "standard", "business", "family", "student"],
    "month": ["January", "March", "June", "September", "November"],
    "feature": ["dashboard", "settings", "reports", "profile", "search", "calendar"],
}

OPENERS = ["", "", "Hello, ", "Hi team, ", "Good morning, ", "Please help, "]
CLOSERS = ["", "", " Thanks.", " Please advise.", " This is urgent.", " Kind regards."]


@dataclass
class Ticket:
    text: str
    label: str


def generate_tickets(n_per_class: int = 200, seed: int = 42) -> list[Ticket]:
    """Generate a balanced synthetic dataset, deterministically."""
    rng = random.Random(seed)
    tickets: list[Ticket] = []
    for label in CLASSES:
        templates = TEMPLATES[label]
        for _ in range(n_per_class):
            template = rng.choice(templates)
            text = template
            for slot, options in SLOTS.items():
                placeholder = "{" + slot + "}"
                while placeholder in text:
                    text = text.replace(placeholder, rng.choice(options), 1)
            if rng.random() < MIXED_INTENT_PROB:
                other = rng.choice([c for c in CLASSES if c != label])
                text = text + ". Also, " + rng.choice(TEMPLATES[other]).lower()
            # Word dropout mimics short, messy real messages.
            words = [w for w in text.split() if rng.random() > WORD_DROPOUT_PROB]
            text = " ".join(words) if words else text
            text = rng.choice(OPENERS) + text + rng.choice(CLOSERS)
            tickets.append(Ticket(text=text, label=label))
    rng.shuffle(tickets)
    return tickets


def stratified_split(
    tickets: list[Ticket], test_fraction: float = 0.2, seed: int = 42
) -> tuple[list[Ticket], list[Ticket]]:
    """Split per class so train and test keep the same class balance."""
    rng = random.Random(seed)
    train: list[Ticket] = []
    test: list[Ticket] = []
    for label in CLASSES:
        group = [t for t in tickets if t.label == label]
        rng.shuffle(group)
        n_test = int(round(len(group) * test_fraction))
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test
