function mean_matrix = get_mean_of_matrices(cell_array)
    % Get the number of cells in the cell array
    n = numel(cell_array);
    
    % Initialize the sum matrix
    sum_matrix = zeros(2, 2);
    
    % Compute the sum of all matrices
    for i = 1:n
        sum_matrix = sum_matrix + cell_array{i};
    end
    
    % Compute the mean matrix
    mean_matrix = sum_matrix / n;
end