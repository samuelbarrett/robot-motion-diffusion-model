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
SOTA_BABEL_FOLDER = "dataset/SOTA_BABEL"
SOTA_BABEL_FILES = ["sota_train", "sota_val"]

class SotaBABELUtility(cmd.Cmd):
    """
    CLI for preparing the BABEL/AMASS dataset
    """
    intro = "Hello. Type help or ? to list available commands.\n"
    prompt = "(SotaBABELUtility) "

    def do_subdataset_prevalence_chart(self, arg):
        """
        count the number of sequences in each subdataset source of AMASS and output a chart to a file.
        """
        pass
    
    def do_babel_filter(self, arg):
        """
        Filter BABEL data based on a list of permitted action categories and save to a JSON file.
        Only keep sequences whose action categories are found in the list of permitted action categories. For sequences with multiple segments, keep only the segments with valid action categories.
        """
        with open(path.join(SOTA_BABEL_FOLDER, "filtered_action_categories.json"), "r", encoding="utf-8") as f:
            action_categories = json.load(f)
            babel_files: dict = SotaBABELUtility.load_babel_files()
            for set_key, set_values in babel_files.items():
                for sid, sequence in list(set_values.items()):
                    if not SotaBABELUtility.check_and_filter_sequence(sequence, action_categories):
                        del set_values[sid]
                if set_values:
                    # write the filtered data
                    with open(path.join(SOTA_BABEL_FOLDER, f"sota_{set_key}.json"), "w", encoding="utf-8") as f:
                        json.dump(set_values, f, indent=4)
        pass
    
    @staticmethod
    def check_and_filter_sequence(sequence: dict, allowed_action_categories: dict) -> bool:
        """
        Check if a sequence contains any action categories that are not in the allowed list.
        If the sequence has multiple separately-labelled segments, only keep segments with valid action categories. If no valid segments, remove the entire sequence.
        """
        act_cats = []
        frame_ann = sequence.get("frame_ann")
        if not frame_ann:
            # no segment-level labels, sequence-level labels only
            act_cats = SotaBABELUtility.get_sequence_action_categories(sequence)
            return SotaBABELUtility.validate_action_categories(allowed_action_categories, act_cats)
        else:
            # include only the valid segments of the sequence
            kept_labels = []
            for label in frame_ann.get("labels") or []:
                act_cats = label.get("act_cat") or []
                if isinstance(act_cats, str):
                    act_cats = [act_cats]
                if SotaBABELUtility.validate_action_categories(allowed_action_categories, act_cats):
                    kept_labels.append(label)
            frame_ann["labels"] = kept_labels
            # seq_ann describes the whole sequence, including removed segments
            sequence["seq_ann"] = None
            return len(kept_labels) > 0
    
    @staticmethod
    def validate_action_categories(allowed_list: dict, action_categories: list) -> bool:
        """
        Check that all action categories in the provided list are present in the allow list.
        """
        for cat in action_categories:
            if cat not in allowed_list:
                return False
        return True

    def do_action_categories(self, arg):
        """
        Output action categories in BABEL to a JSON file.
        """
        babel_files = SotaBABELUtility.load_babel_files()
        action_categories = SotaBABELUtility.get_sequence_label_categories(babel_files.values())
        print("Action categories and counts:\n", action_categories)
        total = 0
        for act_cat, count in action_categories.items():
            total+=count
        print("number of categories:", len(action_categories))
        print("Total action categories assigned:", total)
        with open(path.join(SOTA_BABEL_FOLDER, "babel_action_categories.json"), "w", encoding="utf-8") as f:
            json.dump(action_categories, f, indent=4)
            
    @staticmethod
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

    @staticmethod
    def get_sequence_label_categories(files: list) -> dict:
            """
            Count the action categories (``act_cat``) used at the sequence level.
            """
            labels = {}
            for file in files:
                for sequence in file.values():
                    for act_cat in SotaBABELUtility.get_sequence_action_categories(sequence):
                        labels[act_cat] = labels.get(act_cat, 0) + 1
            return labels
    
    @staticmethod
    def load_babel_files() -> dict:
        babel = {}
        for file in BABEL_FILES:
            babel[file] = json.load(open(path.join(BABEL_FOLDER, file+".json")))
        return babel
            
    def do_exit(self, arg):
        print("Exiting...")
        return True

if __name__ == "__main__":
    SotaBABELUtility().cmdloop()