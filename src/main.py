import os
import sys


def run_preprocess():
    print('Running data preprocessing...')
    ret = os.system('python src/preprocess.py')
    if ret != 0:
        print('Data preprocessing failed.')
        sys.exit(1)


def run_training():
    print('Running training...')
    ret = os.system('python src/train.py')
    if ret != 0:
        print('Training failed.')
        sys.exit(1)


def run_evaluation():
    print('Running evaluation...')
    ret = os.system('python src/evaluate.py')
    if ret != 0:
        print('Evaluation failed.')
        sys.exit(1)


def main():
    print('Starting full experiment pipeline...')
    run_preprocess()
    run_training()
    run_evaluation()
    print('Experiment pipeline completed successfully.')


if __name__ == '__main__':
    main()
