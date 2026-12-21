"""Константы проекта: состав столбцов, допустимые значения, параметры модели."""

TARGET = "Attrition"
# допустимые метки целевого класса и их числовые коды
TARGET_MAPPING = {"No": 0, "Yes": 1}

# числовые признаки, которые использует модель
NUMERIC_FEATURES = [
    "Age", "DistanceFromHome", "Education", "EnvironmentSatisfaction", "JobInvolvement",
    "JobLevel", "JobSatisfaction", "MonthlyIncome", "NumCompaniesWorked", "PercentSalaryHike",
    "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
]

# категориальные признаки и их допустимые значения (из исходного датасета)
CATEGORICAL_VALUES = {
    "BusinessTravel": ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
    "Department": ["Human Resources", "Research & Development", "Sales"],
    "EducationField": ["Human Resources", "Life Sciences", "Marketing", "Medical", "Other",
                       "Technical Degree"],
    "Gender": ["Female", "Male"],
    "JobRole": ["Healthcare Representative", "Human Resources", "Laboratory Technician", "Manager",
                "Manufacturing Director", "Research Director", "Research Scientist",
                "Sales Executive", "Sales Representative"],
    "MaritalStatus": ["Divorced", "Married", "Single"],
    "OverTime": ["No", "Yes"],
}

# обязательные столбцы: без них обработка невозможна
REQUIRED_COLUMNS = [TARGET] + NUMERIC_FEATURES + list(CATEGORICAL_VALUES)

# столбцы, которые удаляются при очистке (ПР3): константы, идентификатор,
# «ставки», не согласующиеся с доходом
COLUMNS_TO_DROP = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber",
                   "DailyRate", "HourlyRate", "MonthlyRate"]

# группы признаков для предобработки (ПР3)
ORDINAL_SCALES = ["Education", "EnvironmentSatisfaction", "JobInvolvement", "JobLevel",
                  "JobSatisfaction", "PerformanceRating", "RelationshipSatisfaction",
                  "StockOptionLevel", "WorkLifeBalance"]
TRAVEL_ORDER = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
BINARY_FEATURES = ["Gender", "OverTime"]
NOMINAL_FEATURES = ["Department", "EducationField", "JobRole", "MaritalStatus"]
SKEW_THRESHOLD = 0.75

# лучшая модель из ПР4
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_C = 10.0
