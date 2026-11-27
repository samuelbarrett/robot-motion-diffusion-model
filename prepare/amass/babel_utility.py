"""
Extract sequence-level action categories from the BABEL dataset and save them to a JSON file.
This file was implemented with the help of the BABEL repository
https://github.com/abhinanda-punnakkal/BABEL/blob/main/notebooks/BABEL_explore.ipynb
"""

import json
from os import path
import cmd

BABEL_FOLDER = "dataset/BABEL/babel_v1.0_release"
BABEL_FILES = ["train", "val"]

class BabelUtility(cmd.Cmd):
    """
    CLI for preparing the BABEL/AMASS dataset
    """
    intro = "Hello. Type help or ? to list available commands.\n"
    prompt = "(babel_utility) "
    
    def do_amass_list(self, arg):
        """
        List the AMASS sub-datasets by prevalence of action categories according to a passed JSON file containing a subset of action categories.
        Returns a sorted list of the largest filtered AMASS sub-datasets by action category prevalence.
        """
        with open(arg, "r", encoding="utf-8") as f:
            action_categories = json.load(f)
            babel_files = BabelUtility.load_babel_files()
            amass_sequences = {}
            for file in babel_files:
                for sequence in file.values():
                    categories = BabelUtility.get_sequence_action_categories(sequence)
                    
                            

    def do_action_categories(self, arg):
        """
        Output action categories in BABEL to a JSON file.
        """
        babel_files = BabelUtility.load_babel_files()
        action_categories = BabelUtility.get_sequence_label_categories(babel_files.values())
        print("Action categories and counts:\n", action_categories)
        total = 0
        for act_cat, count in action_categories.items():
            total+=count
        print("number of categories:", len(action_categories))
        print("Total action categories assigned:", total)
        with open("prepare/amass/babel_action_categories.json", "w", encoding="utf-8") as f:
            json.dump(action_categories, f, indent=4)
            
    def get_sequence_action_categories(sequence: dict) -> list:
        """
        Return a flat list of the action categories (``act_cat``) used at the sequence level.
        """
        seq_ann = sequence.get("seq_ann") or {}
        action_categories = []
        for label in seq_ann.get("labels") or []:
            act_cats = label.get("act_cat") or []
            if isinstance(act_cats, str):
                act_cats = [act_cats]
            action_categories.extend(act_cats)
        return action_categories

    def get_sequence_label_categories(files: list) -> dict:
            """
            Count the action categories (``act_cat``) used at the sequence level.
            """
            labels = {}
            for file in files:
                for sequence in file.values():
                    for act_cat in BabelUtility.get_sequence_action_categories(sequence):
                        labels[act_cat] = labels.get(act_cat, 0) + 1
            return labels
    
    def load_babel_files() -> dict:
        babel = {}
        for file in BABEL_FILES:
            babel[file] = json.load(open(path.join(BABEL_FOLDER, file+".json")))
        return babel
            
    def do_exit(self, arg):
        print("Exiting...")
        return True

if __name__ == "__main__":
    BabelUtility().cmdloop()