import numpy as np
import pandas as pd
import altair as alt
from vega_datasets import data


'''
I really enjoyed learning about data visulations in this course, so I decided to explore the Altair package for Python.

1. Introduction to Altair
Altair is a declarative statistical visualization library for Python, based on Vega and Vega-Lite. It allows users to create
a wide range of visualizations with fairly concise and easy-to-read code. 

Data visualizations with Altair are centered around defining a "Chart" object and supplying it with data in the form of a dataframe. 
From there, users can specify how the data should be visualized using "mark" attributes and "encodings" to map data columns to visual properties.
The main idea behind creating visualizations with Altair is linking data columns and visual encoding channels. Using Altair to its fullest, 
users can generate highly customizable visualizations such as layered charts, geographic maps, and interactive plots of all kinds.

2. Advantages and Limitations of Using Altair
One of the major advantages of using Altair is its declarative syntax, which generally helps users describle what they want to plot instead of 
spending time figuring out how it should be displayed. This makes the code more readable than a package such as Matplotlib for many users.
Another advantage is that Altair has built-in interactivity which allows users to pan or zoom on charts or see tooltip values with almost no extra code needed.
All of the visualtions created with Altair have a modern look and feel, and they pair seamlessly with pandas dataframes, which is extremely useful.
On the downside, a major limitation of Altair is that is has a maximum dataset size limit of 5000 rows. There are workarounds, but they require external files
or additional code and steps to implement. Other data visulatization tools such as Seaborn and Matplotlib do not have this limit. Additionally, Altair
does have a wide range of available chart types, but other tools such as Matplotlib support even more. However, these other tools require extra code for implementation.
Finally, Altair renders its visualtizations with HTML, so Juypter-friendly environments are required. Other visualization tools do not always require this.
**For this assignment I will save the visualizations as HTML files so they can be opened in a web browser. I will also include .png version for easy viewing.**

Since Altair is built on Vega and Vega-lite I decided to also import and explore the vega_datasets package, which contains example datasets. I will also use one of 
the datasets from the Module 13 assignment to show an additional visualtization with biomedical data.

3. Library Demonstations and Example Datasets
'''

# Loaded example datasets 'disasters' and 'iris' from vega_datasets
disaster_data = data.disasters()
iris_data = data.iris()

# Loaded example arrhythmia dataset from class assignment
arrhythmia_data = pd.read_csv('arrhythmia.data', header=None).iloc[:, :15]
arrhythmia_data.columns = ['age', 'sex', 'height', 'weight', 'QRS_duration', 'PR_interval', 'QT_interval','T_interval', 'P_interval', 'QRS', 'T', 'P', 'QRST', 'J', 'heart_rate']
arrhythmia_data['BMI'] = arrhythmia_data['weight'] / ((arrhythmia_data['height']/100) ** 2)
arrhythmia_data['heart_rate'] = pd.to_numeric(arrhythmia_data['heart_rate'], errors='coerce')  # Converted heart_rate to numeric, setting errors to NaN
arrhythmia_data = arrhythmia_data.replace('?', np.nan).dropna() 

# 3.1 - Created a box plot of the petal aspect ratio for representative iris species

# Made new column containing petal aspect ratio
iris_data['petal_aspect_ratio'] = (iris_data['petalLength'] / iris_data['petalWidth']).round(3)

boxPlot = alt.Chart(iris_data).mark_boxplot(extent='min-max', size=60).encode(
    x=alt.X(
        'species:N', # Set data for x-axis to species
        title= 'Iris Species'
    ),
    y=alt.Y(
        'petal_aspect_ratio:Q', # Set data for y-axis to petal aspect ratio
        title='Petal Aspect Ratio (Length / Width)'
    ),
    color= alt.Color('species:N', legend=None) # Each species has its own color, no legend needed
).properties(
    width=640,    # ~8 inches at 80px/in
    height=480,   # ~6 inches at 80px/in
    title=alt.TitleParams(
        text='Box Plot of Petal Aspect Ratio by Iris Species',
        fontSize=18,
    )
).configure_axis(
    labelFontSize=12,
    titleFontSize=14,
    titleFontWeight='bold'
)

boxPlot.save('box_plot.html') # Saves chart as HTML file so it can be viewed in a browser


# 3.2 - Created a stacked area chart of natural disaster data over time

# Made a subset of the disaster data from 1970 onward
disaster_data_subset = disaster_data[(disaster_data['Entity'] != 'All natural disasters') & (disaster_data['Year'] >= 1970)]

min_year = disaster_data_subset['Year'].min()
max_year = disaster_data_subset['Year'].max()
year_range = list(range(min_year - min_year % 10, max_year + 1, 10))

stackedArea = alt.Chart(disaster_data_subset).mark_area().encode(
    x=alt.X('Year:O', # x-axis is year
            axis=alt.Axis(
                title='Year',
                values=year_range
            )
    ),
    y=alt.Y('Deaths:Q', title='Number of Deaths'), # y-axis is number of deaths
    color=alt.Color(
        'Entity:N', # Different color for each disaster type
        legend=alt.Legend(
            title='Disaster Type'
            )
        ),
    tooltip=['Year', 'Entity', 'Deaths'],
).properties(
    width=640,
    height=480,
    title=alt.TitleParams(
        text=f'Worldwide Natural Disaster Deaths ({min_year} - {max_year})',
        fontSize=18,
    )
).configure_axis(
    labelFontSize=12,
    titleFontSize=14,
    titleFontWeight='bold'
)

stackedArea.save('stacked_area_chart.html')

# 3.3 - Created a scatter plot of arrhythmia data showing relationship between BMI and heart rate distinguished by age group and sex

# Made Sex label and Age Group columns for better readability in the plot legends
code_to_label = {0: 'Male', 1: 'Female'}
arrhythmia_data['sex_label'] = arrhythmia_data['sex'].map(code_to_label)
arrhythmia_data['age_group'] = arrhythmia_data['age'].apply(lambda x: '20 and Under' if x < 21 else ('21-40' if x < 41 else ('41-60' if x < 61 else 'Over 60')))

scatterPlot = alt.Chart(arrhythmia_data).mark_point(size=60, opacity=0.9).encode(
    x=alt.X('BMI:Q', title='Body Mass Index (BMI)'), # x-axis is BMI
    y=alt.Y('heart_rate:Q', title='Heart Rate (beats per minute)'), # y-axis is heart rate
    shape=alt.Shape('sex_label:N', legend=alt.Legend(title='Sex')), # Different shape for male and female
    color=alt.Color(
        'age_group:N', # Different color per age group
        legend=alt.Legend(title='Age Group')
        ),
).properties(
    width=640,
    height=480,
    title=alt.TitleParams(
        text='Scatter Plot of BMI and Heart Rate by Age Group and Sex',
        fontSize=18,
    )
).configure_axis(
    labelFontSize=12,
    titleFontSize=14,
    titleFontWeight='bold'
)

scatterPlot.save('scatter_plot.html')