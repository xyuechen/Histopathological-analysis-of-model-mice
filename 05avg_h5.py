import h5py
import torch
import numpy as np
import os
import glob

def process_single_h5(input_path, output_path):
    """
    Process a single h5 file, compute the average of each column in features, and save as pt file
    
    Parameters:
    input_path: Path of input h5 file
    output_path: Path of output pt file
    """
    
    # Check if input file exists
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file {input_path} does not exist")
    
    # Read h5 file
    with h5py.File(input_path, 'r') as h5_file:
        # Check required key exists
        if 'features' not in h5_file:
            raise ValueError(f"Key 'features' not found in h5 file {input_path}")
        
        # Load features data
        features = h5_file['features'][:]
        print(f"  Data shape: {features.shape}")
        print(f"  Data dtype: {features.dtype}")
    
    # Validate features dimension
    if len(features.shape) != 2 or features.shape[1] != 1024:
        raise ValueError(f"Invalid features shape, expected N*1024, current shape: {features.shape}")
    
    # Calculate mean value for each column
    column_means = np.mean(features, axis=0, dtype=np.float32)
    
    # Convert to torch tensor
    column_means_tensor = torch.tensor(column_means, dtype=torch.float32)
    
    # Save as pt file
    torch.save(column_means_tensor, output_path)
    
    return column_means

def batch_process_h5_to_pt(input_dir, output_dir, file_extension='.h5'):
    """
    Batch process all h5 files under target directory, compute column-wise mean of features and save as pt files
    
    Parameters:
    input_dir: Directory containing input h5 files
    output_dir: Directory to save output pt files
    file_extension: Target file extension, default '.h5'
    """
    
    # Check input directory existence
    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"Input directory {input_dir} does not exist")
    
    # Create output directory if it does not exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Search all target files
    search_pattern = os.path.join(input_dir, f'*{file_extension}')
    h5_files = glob.glob(search_pattern)
    
    if not h5_files:
        print(f"No {file_extension} files found under directory {input_dir}")
        return
    
    print(f"Found {len(h5_files)} {file_extension} files, start batch processing...")
    
    # Process counters
    success_count = 0
    error_count = 0
    
    for i, input_path in enumerate(h5_files, 1):
        # Get filename without path and extension
        filename = os.path.basename(input_path)
        filename_without_ext = os.path.splitext(filename)[0]
        
        # Build output file path
        output_filename = f"{filename_without_ext}.pt"
        output_path = os.path.join(output_dir, output_filename)
        
        print(f"\nProcessing file {i}/{len(h5_files)}: {filename}")
        
        try:
            result = process_single_h5(input_path, output_path)
            print(f"  Successfully generated PT file: {output_filename}")
            print(f"  Result shape: {result.shape}")
            print(f"  First 10 mean values: {result[:10]}")
            success_count += 1
            
        except Exception as e:
            print(f"  Failed to process: {str(e)}")
            error_count += 1
    
    # Print final statistics
    print(f"\nBatch processing finished!")
    print(f"Total files: {len(h5_files)}")
    print(f"Successfully processed: {success_count}")
    print(f"Failed files: {error_count}")
    
    return success_count, error_count

if __name__ == "__main__":
    # Batch processing config
    input_directory = r"./h5_files/"  # Directory of input h5 files
    output_directory = r"./simple/"   # Directory to save output pt files
    
    try:
        success, error = batch_process_h5_to_pt(input_directory, output_directory)
        
        if success > 0:
            print(f"\n{success} PT files generated successfully in directory: {output_directory}")
        else:
            print("\nNo files processed successfully")
            
    except Exception as e:
        print(f"Error occurred during batch processing: {str(e)}")