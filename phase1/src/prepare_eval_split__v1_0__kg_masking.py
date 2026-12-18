import random
import csv

INPUT_FILE = "triples.csv"
TRAIN_FILE = "triples_train.csv"
TEST_FILE = "triples_test.csv"
TEST_SIZE = 50  

def load_triples(path):
    with open(path, 'r', encoding='utf-8') as f:
        triples = [line.strip().split(',') for line in f if line.strip()]
    return triples

def save_triples(path, triples):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        for t in triples:
            writer.writerow(t)

if __name__ == "__main__":
    all_triples = load_triples(INPUT_FILE)
    print(f"[INFO] Total triples: {len(all_triples)}")

    test_triples = random.sample(all_triples, TEST_SIZE)
    train_triples = [t for t in all_triples if t not in test_triples]

    save_triples(TRAIN_FILE, train_triples)
    save_triples(TEST_FILE, test_triples)

    print(f"[INFO] Train set: {len(train_triples)} triples")
    print(f"[INFO] Test set: {len(test_triples)} triples saved to {TEST_FILE}")
