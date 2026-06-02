"""Dataset-specific constants for the personalized learning project."""

TARGET_COLUMN = "Dropout_Likelihood"
ID_COLUMN = "Student_ID"

NUMERIC_FEATURES = [
    "Age",
    "Time_Spent_on_Videos",
    "Quiz_Attempts",
    "Quiz_Scores",
    "Forum_Participation",
    "Assignment_Completion_Rate",
    "Final_Exam_Score",
    "Feedback_Score",
]

NOMINAL_FEATURES = [
    "Gender",
    "Course_Name",
    "Learning_Style",
]

ORDINAL_FEATURES = [
    "Education_Level",
    "Engagement_Level",
]

ORDINAL_CATEGORIES = {
    "Education_Level": [
        "High School",
        "Undergraduate",
        "Postgraduate",
    ],
    "Engagement_Level": [
        "Low",
        "Medium",
        "High",
    ],
}

TARGET_MAPPING = {
    "No": 0,
    "Yes": 1,
}

FEATURE_COLUMNS = [*NUMERIC_FEATURES, *NOMINAL_FEATURES, *ORDINAL_FEATURES]
REQUIRED_COLUMNS = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
