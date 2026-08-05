import csv
import os

def remove_rows_not_matching_files(csv_path, directory_path, deleted_rows_path):
    
    existing_files = set()
    for file in os.listdir(directory_path):
        filename = file.replace('.h5', '.svs')
        existing_files.add(filename)

    
    rows_to_keep = []
    rows_to_delete = []
    with open(csv_path, 'r', newline='') as csvfile:
        reader = csv.reader(csvfile)
        headers = next(reader)  
        rows_to_keep.append(headers)  
        rows_to_delete.append(headers) 
        for row in reader:
            if row[0] in existing_files:
                rows_to_keep.append(row)  
            else:
                rows_to_delete.append(row) 

    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(rows_to_keep)  


    with open(deleted_rows_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(rows_to_delete)  


csv_file_path = r'./result/svs/process_list_autogen.csv'
directory_path = r'./result/svs/patches'
deleted_rows_path = r'./result/svs/deleted_rows.csv'


remove_rows_not_matching_files(csv_file_path, directory_path, deleted_rows_path)