# Project - AIML
## Personal Details
Name: Shashwat Pandey\
Roll Number: 25BCE10368\
Degree: B.Tech CSE Core
## AI Based Spam Filter (Naive Bayes from Scratch)
A lightweight, transparent, and fully functional Spam Filter built entirely in Python without using external Machine Learning libraries (like scikit-learn). This project demonstrates the fundamental mathematics behind Natural Language Processing (NLP) and Bayes' Theorem.
###  Overview
Topic: AI Spam Filter (Manual Implementation)

Subject: Fundamentals in AI and ML

Technique: Naive Bayes Classifier (Multinomial)

Input: Text Messages (SMS/Email)

Output: Classification (SPAM or NOT SPAM) with Confidence Score.

Unlike commercial "black-box" models, this project manually implements:

Tokenization: Breaking text into a "bag of words".

Probability Calculation: Using Bayes' Theorem.

Laplace Smoothing: Handling unknown words (alpha=1)

Log-Likelihood: Preventing arithmetic underflow.
### Features
Zero Dependencies: Runs on standard Python (math, re only).

Instant Training: Includes a hardcoded dataset for immediate demonstration.

Interactive Interface: CLI-based tool to test custom messages in real-time.

Educational Code: Heavily commented to explain the math behind every function.
### Installation & Usage
Prerequisites

Python 3.8 or higher.

How to Run

Clone the repository or download the files.

Navigate to the folder containing the script.

Run the following command:

python manual_spam_filter.py

The system will train instantly and prompt you for input.

Type a message (e.g., "Win a free cash prize") to see the result.

Type exit to close the program.
### The Math Behind It
The core formula used to classify a message is Bayes' Theorem: p(spam|W) = P(W|spam).P(spam)/P(W)

To prevent the "Zero Frequency Problem" (where a new word crashes the probability to 0), we use Laplace Smoothing: P(W|C) = (count(W,C) + 1)/count(C) + |V| + 1
### Sample Output
=== Custom Spam Filter (No External Libraries) === Training model from scratch (calculating probabilities)... Learned 154 unique words. System ready. Type a message to check.

Enter message: Urgent! Claim your lottery reward now Result: SPAM (Score: -14.52) Enter message: Hey, are we still meeting for lunch? Result: NOT SPAM (Score: -12.30)
