"""
Prepare JSON files for SOTA_BABEL dataset, a filtered subset of the BABEL dataset.
This file was implemented with the help of the BABEL repository to understand how to parse the data.
https://github.com/abhinanda-punnakkal/BABEL/blob/main/notebooks/BABEL_explore.ipynb
"""

import json
import random
from os import path
import cmd

BABEL_FOLDER = "dataset/BABEL/babel_v1.0_release"
BABEL_FILES = ["train", "val"]
SOTA_BABEL_FOLDER = "dataset/SOTA_BABEL"
SOTA_BABEL_FILES = ["sota_train", "sota_val"]

# Constants for filtering BABEL annotated motion capture segments
MINIMUM_SEGMENT_DURATION = 1.0
MAXIMUM_SEGMENT_DURATION = 9.8 # 196 frames at 20 fps
MAX_SEGMENTS_PER_ACTION_CATEGORY = 300
TRUNCATE_RANDOM_SEED = 0

class SotaBABELUtility(cmd.Cmd):
    """
    CLI for preparing the BABEL/AMASS dataset for Sota.
    """
    intro = "Hello. Type help or ? to list available commands.\n"
    prompt = "(SotaBABELUtility) "

    def do_babel_filter(self, arg):
        """
        Filter BABEL data based the following:
        - a list of permitted action categories
        - a minimum and maximum segment duration in seconds
        Only keep sequences whose action categories are found in the list of permitted action categories, and whose durations are within the bounds required by MDM (196 frame cap per segment). 
        For sequences with multiple segments, keep only the segments that meet these rules.
        """
        with open(path.join(SOTA_BABEL_FOLDER, "v2_filtered_action_categories.json"), "r", encoding="utf-8") as f:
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
    
    def do_babel_truncate(self, arg):
        """
        Limit the BABEL dataset to a maximum number of segments per action category.
        Segments are selected in a fixed random order, with the segments containing the rarest action categories first, so that rare categories are not lost to more common ones sharing the same segment.
        """
        sota_babel_files: dict = SotaBABELUtility.load_files(SOTA_BABEL_FOLDER, SOTA_BABEL_FILES)
        for set_key, set_values in sota_babel_files.items():
            SotaBABELUtility.truncate_sequences(set_values)
            print(f"{set_key}: kept", len(set_values), "sequences")
            # write the truncated data
            with open(path.join(SOTA_BABEL_FOLDER, f"{set_key}_truncated.json"), "w", encoding="utf-8") as f:
                json.dump(set_values, f, indent=4)
                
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
    def truncate_sequences(sequences: dict) -> None:
        """
        Keep at most MAX_SEGMENTS_PER_ACTION_CATEGORY segments per action category.
        A segment is only kept if every one of its action categories is still under the limit.
        """
        category_counts = SotaBABELUtility.get_all_action_categories([sequences])
        segments = SotaBABELUtility.get_segments_from_sequences(sequences)

        # shuffle, then sort by rarest action categories first
        random.Random(TRUNCATE_RANDOM_SEED).shuffle(segments)
        segments.sort(key=lambda segment: min((category_counts[cat] for cat in segment[2]), default=0))
        kept_segments = set()
        kept_counts = {}
        for sid, index, act_cats in segments:
            if all(kept_counts.get(cat, 0) < MAX_SEGMENTS_PER_ACTION_CATEGORY for cat in act_cats):
                kept_segments.add((sid, index))
                for cat in act_cats:
                    kept_counts[cat] = kept_counts.get(cat, 0) + 1
        # finally remove segments that are not in the kept_segments set
        SotaBABELUtility.remove_segments_from_sequences(sequences, segments_to_keep=kept_segments)
                    
    @staticmethod
    def get_segments_from_sequences(sequences: dict) -> list:
        """
        Return a flat list of all segments in the provided sequences.
        Each segment is represented as a tuple of (sequence_id, segment_index, set_of_action_categories).
        """
        segments = []
        for sid, sequence in sequences.items():
            frame_ann = sequence.get("frame_ann")
            if not frame_ann:
                # no segment-level labels i.e., one segment for the entire sequence
                act_cats = SotaBABELUtility.get_action_categories_by_annotation(sequence, "seq_ann")
                segments.append((sid, None, set(act_cats)))
            else:
                # get each segment
                for index, label in enumerate(frame_ann.get("labels") or []):
                    act_cats = SotaBABELUtility.get_label_action_categories(label)
                    segments.append((sid, index, set(act_cats)))
        return segments
    
    @staticmethod
    def remove_segments_from_sequences(sequences: dict, segments_to_keep: set):
        """
        Remove segments from a dictionary of sequences
        """
        for sid, sequence in list(sequences.items()):
            frame_ann = sequence.get("frame_ann")
            if not frame_ann:
                # delete entire sequence since it is the only segment
                if (sid, None) not in segments_to_keep:
                    del sequences[sid]
            else:
                # delete the segment from the sequence it belongs to, based on segment index
                sequence["frame_ann"]["labels"] = [label for index, label in enumerate(frame_ann.get("labels") or []) if (sid, index) in segments_to_keep]
                if not sequence["frame_ann"]["labels"]:
                    del sequences[sid]
    
    @staticmethod
    def check_and_filter_sequence(sequence: dict, allowed_action_categories: dict) -> bool:
        """
        Check if a sequence contains any action categories that are not in the allowed list, or if it exceeds the allowed duration. If so, remove the sequence from the dataset.
        If the sequence has multiple separately-labelled segments, only keep segments with valid action categories and durations. If no valid segments, remove the entire sequence.
        """
        act_cats = []
        frame_ann = sequence.get("frame_ann")
        if not frame_ann:
            # no segment-level labels, sequence-level labels only
            if sequence.get("dur") < MINIMUM_SEGMENT_DURATION or sequence.get("dur") > MAXIMUM_SEGMENT_DURATION:
                return False
            act_cats = SotaBABELUtility.get_action_categories_by_annotation(sequence, "seq_ann")
            return SotaBABELUtility.validate_action_categories(allowed_action_categories, act_cats)
        else:
            # include only the valid segments of the sequence
            kept_labels = []
            for label in frame_ann.get("labels") or []:
                duration = label.get("end_t") - label.get("start_t")
                if duration < MINIMUM_SEGMENT_DURATION or duration > MAXIMUM_SEGMENT_DURATION:
                    continue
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