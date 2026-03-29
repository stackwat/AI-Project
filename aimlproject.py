import math
import re

class ManualNaiveBayes:
    def __init__(self):
        self.spam_word_counts = {}
        self.ham_word_counts = {}
        
        self.spam_total_words = 0
        self.ham_total_words = 0
        
        self.spam_msg_count = 0
        self.ham_msg_count = 0
        
        self.vocabulary = set()
        
        self.prob_spam_prior = 0.0
        self.prob_ham_prior = 0.0
        
        self.smoothing_alpha = 1

    def clean_text(self, text):
        text = text.lower()
        words = re.findall(r'\b\w+\b', text)
        return words

    def train(self, training_data):
        print("Training model from scratch (calculating probabilities)...")
        total_msgs = len(training_data)
        
        for text, label in training_data:
            words = self.clean_text(text)
            
            if label == 'spam':
                self.spam_msg_count += 1
                for word in words:
                    self.spam_word_counts[word] = self.spam_word_counts.get(word, 0) + 1
                    self.spam_total_words += 1
                    self.vocabulary.add(word)
            else:
                self.ham_msg_count += 1
                for word in words:
                    self.ham_word_counts[word] = self.ham_word_counts.get(word, 0) + 1
                    self.ham_total_words += 1
                    self.vocabulary.add(word)

        self.prob_spam_prior = self.spam_msg_count / total_msgs
        self.prob_ham_prior = self.ham_msg_count / total_msgs
        
        print(f"Learned {len(self.vocabulary)} unique words.")
        print(f"Processed {self.spam_msg_count} spam and {self.ham_msg_count} non-spam messages.")

    def calculate_word_probability(self, word, is_spam_class):
        vocab_size = len(self.vocabulary)
        
        if is_spam_class:
            numerator = self.spam_word_counts.get(word, 0) + self.smoothing_alpha
            denominator = self.spam_total_words + (self.smoothing_alpha * vocab_size)
        else:
            numerator = self.ham_word_counts.get(word, 0) + self.smoothing_alpha
            denominator = self.ham_total_words + (self.smoothing_alpha * vocab_size)
            
        return numerator / denominator

    def predict(self, message):
        words = self.clean_text(message)
        
        spam_score = math.log(self.prob_spam_prior)
        ham_score = math.log(self.prob_ham_prior)
        
        for word in words:
            if word in self.vocabulary:
                spam_score += math.log(self.calculate_word_probability(word, True))
                ham_score += math.log(self.calculate_word_probability(word, False))
        
        if spam_score > ham_score:
            return "SPAM", spam_score
        else:
            return "NOT SPAM", ham_score


def get_manual_dataset():
    return [
        ("Win a cash prize now", "spam"),
        ("Urgent reply needed for your free ticket", "spam"),
        ("Click here to claim your reward", "spam"),
        ("Your account is locked verify immediately", "spam"),
        ("Cheap watches and meds buy now", "spam"),
        ("You have won a lottery", "spam"),
        ("Limited time offer exclusively for you", "spam"),
        ("Crypto investment huge returns guaranteed", "spam"),
        ("Lose weight fast with this pill", "spam"),
        ("Make money from home quickly", "spam"),
        ("Congratulations you are a winner", "spam"),
        ("Double your income in one week", "spam"),
        ("100% free just sign up", "spam"),
        
        ("Meeting is at 5pm today", "ham"),
        ("Hey how are you doing", "ham"),
        ("Don't forget to buy milk", "ham"),
        ("Can we reschedule our call?", "ham"),
        ("I will be late for work", "ham"),
        ("The project deadline is Monday", "ham"),
        ("Let's grab lunch tomorrow", "ham"),
        ("Did you see the game last night", "ham"),
        ("Please review the attached document", "ham"),
        ("Walking the dog right now", "ham"),
        ("Happy birthday have a great one", "ham"),
        ("Where are the keys?", "ham"),
        ("Thanks for your help yesterday", "ham")
    ]

if __name__ == "__main__":
    print("=== Custom Spam Filter (No External Libraries) ===")
    
    classifier = ManualNaiveBayes()
    
    data = get_manual_dataset()
    
    classifier.train(data)
    
    print("\nSystem ready. Type a message to check.")
    print("Type 'exit' to quit.\n")
    
    while True:
        try:
            user_input = input("Enter message: ")
            
            if user_input.lower() in ['exit', 'quit', 'q']:
                break
                
            if not user_input.strip():
                continue
                
            prediction, score = classifier.predict(user_input)
            
            if prediction == "SPAM":
                print(f"Result: \033[91m{prediction}\033[0m (Score: {score:.2f})")
            else:
                print(f"Result: \033[92m{prediction}\033[0m (Score: {score:.2f})")
            print("-" * 30)
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break