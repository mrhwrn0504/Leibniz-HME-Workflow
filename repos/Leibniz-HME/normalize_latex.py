import sys
import re
import json



def loadtxt(filepath):
    txtdict = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for idx, line in enumerate(lines):
            name= line.split('\t')[0].strip()
            latex = line.split('\t')[1].strip()
            txtdict[name] = latex
    return txtdict

def normlatex(string: str) -> str:
        """Wrap the next non-space character after '^' into '{ <char> }'.

        Examples:
            '+ a ^ 3 b' -> '+ a ^ { 3 } b'

        Behavior:
        - Only single non-space character is wrapped (not multi-char tokens).
        - If '^' is already followed by a brace ('^{'), it is left unchanged.
        - Preserves surrounding spaces; output uses the form '^ { X }'.
        """

        # replace each occurrence of '^' or '_' + optional spaces + single
        # non-space char, but only when not followed by an opening brace.
        # e.g. '^ 3' -> '^ { 3 }', '_ x' -> '_ { x }'
        def _repl(m: re.Match) -> str:
            sym = m.group(1)
            ch = m.group(2)
            return f"{sym} {{ {ch} }}"

        return re.sub(r"([_^])\s*(?!\{)(\S)", _repl, string)

def compare(jsonpath, txtdict):
    all = 0
    correct = 0
    with open(jsonpath, 'r', encoding='utf-8') as f:
        data = json.load(f)
        for name in data:
            all += 1
            latex = data[name]
            # remove all $ in latex
            latex = normlatex(latex.replace('$', ''))
            # remove all ' ' in latex
            latex = latex.replace(' ', '') 
            gt = txtdict[name]
            gt = gt.replace(' ', '')
            if latex == gt:
                correct += 1
            else:
                print(f"Mismatch for {name}:")
                print(f"  Generated: {latex}")
                print(f"  Groundtruth: {gt}")
                print('---------')
    return correct, all

        
    # return data

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("python3 normalize_latex.py <inputfile>")
        sys.exit(1)
    inputfile = sys.argv[1]
    print(f"Normalizing LaTeX in file: {inputfile}")
    outputfile = inputfile.replace('.txt', '_normed.txt')

    txtdict = loadtxt(inputfile)
    newtxtdict = {}
    for key in txtdict:
        norm = normlatex(txtdict[key])
        newtxtdict[key] = norm
    # write to output file
    # with open(outputfile, 'w', encoding='utf-8') as f:
    #     for key in newtxtdict:
    #         f.write(f"{key}\t{newtxtdict[key]}\n")
    # print(f"Normalized LaTeX written to: {outputfile}")

    correct, all = compare('exps/results/hme_images_Qwen3FP8_wc_test.json', newtxtdict)
    print(f"Correct: {correct} / {all}, Accuracy: {correct / all:.4f}")