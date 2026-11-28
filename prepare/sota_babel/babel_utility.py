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

    def do_babel_filter(self, arg):
        """
        Filter BABEL data based on a list of permitted action categories and save to a JSON file.
        Only keep sequences whose action categories are found in the list of permitted action categories. For sequences with multiple segments, keep only the segments with valid action categories.
        """
        with open(path.join(SOTA_BABEL_FOLDER, "filtered_action_categories.json"), "r", encoding="utf-8") as f:
            action_categories = json.load(f)
            babel_files: dict = SotaBABELUtility.load_files(BABEL_FOLDER, BABEL_FILES)
            for set_key, set_values in babel_files.items():
                for sid, sequence in list(set_values.items()):
                    # filter out sequences with invalid action categories, and remove invalid segments from sequences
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
            act_cats = SotaBABELUtility.get_action_categories_by_annotation(sequence, "seq_ann")
            return SotaBABELUtility.validate_action_categories(allowed_action_categories, act_cats)
        else:
            # include only the valid segments of the sequence
            kept_labels = []
            for label in frame_ann.get("labels") or []:
                act_cats = SotaBABELUtility.get_label_action_categories(label)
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
        Output action categories in BABEL annotations to a JSON file.
        """
        babel_files = SotaBABELUtility.load_files(BABEL_FOLDER, BABEL_FILES)
        action_categories = SotaBABELUtility.get_all_action_categories(babel_files.values())
        print("Action categories and counts:\n", action_categories)
        total = 0
        for act_cat, count in action_categories.items():
            total+=count
        print("number of categories:", len(action_categories))
        print("Total action categories assigned:", total)
        with open(path.join(SOTA_BABEL_FOLDER, "babel_action_categories.json"), "w", encoding="utf-8") as f:
            json.dump(action_categories, f, indent=4)

    @staticmethod
    def get_all_action_categories(files: list) -> dict:
        """
        Retrieve the action categories and their counts from the provided BABEL dataset files.
        """
        labels = {}
        for file in files:
            for sequence in file.values():
                act_cats = SotaBABELUtility.get_action_categories_by_annotation(sequence, "seq_ann")
                act_cats += SotaBABELUtility.get_action_categories_by_annotation(sequence, "frame_ann")
                for act_cat in act_cats:
                    labels[act_cat] = labels.get(act_cat, 0) + 1
        return labels
            
    @staticmethod
    def get_action_categories_by_annotation(obj: dict, annotation_key: str) -> list:
        """
        Return a flat list of the action categories used in the given object.
        annotation_key: the key for the sub-object to search in (either seq_ann or frame_ann).
        """
        ann = obj.get(annotation_key) or {}
        action_categories = []
        for label in ann.get("labels") or []:
            action_categories.extend(SotaBABELUtility.get_label_action_categories(label))
        return action_categories

    @staticmethod
    def get_label_action_categories(label: dict) -> list:
        """
        Return the action categories of a single annotation label as a list.
        """
        act_cats = label.get("act_cat") or []
        if isinstance(act_cats, str):
            act_cats = [act_cats]
        return act_cats
    
    @staticmethod
    def load_files(folder: str, files: list) -> dict:
        babel = {}
        for file in files:
            babel[file] = json.load(open(path.join(folder, file+".json")))
        return babel
            
    def do_exit(self, arg):
        print("Exiting...")
        return True

if __name__ == "__main__":
    SotaBABELUtility().cmdloop()