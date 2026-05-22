function run_spider_ga()
    addpath(genpath(pwd));
    % genetic algorithm 


    % joint angle range
    % coxa: -30° to +30°
    % femur: -60° to -30°
    % tibia: -30° to +30°

    % ga parameters
    pop_size = 30;
    n_genes = 24;  
    n_generations = 300;
    crossover_rate = 0.7; 
    mutation_rate = 0.1;  


    population = zeros(pop_size, n_genes);
    for i = 1:pop_size
        for j = 1:n_genes
            % corresponding joint type check
            joint_type = mod(j-1, 3) + 1;
            
            if joint_type == 1
                % coxa range
                population(i, j) = -pi/6 + (pi/3) * rand();
            elseif joint_type == 2
                % femur range (slightly restricted)
                population(i, j) = -pi/3 + (pi/6) * rand();
            else
                % tibia range
                population(i, j) = -pi/6 + (pi/3) * rand();
            end
        end
    end

    % storing best solution from each generation
    best_solutions = zeros(n_generations, n_genes);
    best_fitness_history = zeros(n_generations, 1);

    % primary ga loop
    for gen = 1:n_generations
        % current population fitness evaluation
        fitness = zeros(pop_size, 1);
        for i = 1:pop_size
            fitness(i) = spider_fitness(population(i, :));
        end

        % current best individual 
        [best_fit, best_idx] = max(fitness);
        
        % store best individual value
        best_solutions(gen, :) = population(best_idx, :);
        best_fitness_history(gen) = best_fit;
        
        fprintf('Generation %d | Best Fitness: %.4f\n', gen, best_fit);

        % create the next generation
        new_pop = zeros(size(population));
        for i = 1:2:pop_size
            p1 = tournament_select(population, fitness);
            p2 = tournament_select(population, fitness);

            % crossover
            if rand < crossover_rate
                [child1, child2] = single_point_crossover(p1, p2);
            else
                child1 = p1; child2 = p2;
            end

            % mutate children
            child1 = mutate_realistic(child1, mutation_rate);
            child2 = mutate_realistic(child2, mutation_rate);

            new_pop(i,:)   = child1;
            new_pop(i+1,:) = child2;
        end

        population = new_pop;

        % display current best pose
        if mod(gen, 1) == 0 || gen == n_generations
            figure(2);
            plot_spider_pose(population(best_idx, :));
            title(sprintf('Best Pose at Generation %d (Fitness: %.4f)', gen, best_fit));
            drawnow;
        end
    end

    % summary of ga run
    fprintf('optimization complete \n');

    % display best overall solution
    [~, best_overall_idx] = max(best_fitness_history);
    best_solution = best_solutions(best_overall_idx, :);
    fprintf('best overall fitness: %.4f at generation %d\n', best_fitness_history(best_overall_idx), best_overall_idx);
    fprintf('\nbest solution found:\n');
    disp(best_solution);
    
    % show best solution
    figure(1); clf;
    plot_spider_pose(best_solution);
    title(sprintf('best overall pose (gen %d, fitness: %.4f)', best_overall_idx, best_fitness_history(best_overall_idx)));
    
    % show fitness convergence
    figure(3); clf;
    plot(1:n_generations, best_fitness_history, 'b-', 'LineWidth', 2);
    xlabel('generation');
    ylabel('best fitness');
    title('ga convergence: spider forward walking gait evolution');
    grid on;
    
    % save results of ga to file
    save('best_solutions_300x24.mat', 'best_solutions', 'best_fitness_history');
    fprintf('\nsaved 300x24 matrix to: best_solutions_300x24.mat\n');
    fprintf('each row = best pose from that generation\n');
end

function f = spider_fitness(angles)

    % reward foot positions moving forward along x-axis
    % tripod 1 - feet push forward
    % tripod 2 - feet push backward
    % create walking stride on xy plane


    try
        % compute foot positions of all legs
        n_legs = 8;
        segment_lengths = [1.2, 0.7, 1.0];
        a = 1.5; b = 1.0;
        left_leg_angles = deg2rad([45, 75, 105, 135]);
        right_leg_angles = deg2rad([-135, -105, -75, -45]);
        base_angles = [left_leg_angles, right_leg_angles];
        
        % minimise average foot z height
        z_sum = 0;
        foot_positions = zeros(n_legs, 3);
        
        for i = 1:n_legs
            idx = (i-1)*3 + 1;
            [~,~,~,j4] = forward_leg_kinematics2( ...
                [a*cos(base_angles(i)), b*sin(base_angles(i)), 0], ...
                base_angles(i), ...
                angles(idx:idx+2), ...
                segment_lengths);
            z_sum = z_sum + j4(3);
            foot_positions(i, :) = j4;
        end
        
        avg_z = z_sum / n_legs;
        f_height = 1 / (1 + abs(avg_z));
        
        % compute left-right symmetry error
        symmetry_errors = 0;
        leg_pairs = [1 5; 2 6; 3 7; 4 8];
        
        for p = 1:size(leg_pairs, 1)
            left_idx = leg_pairs(p, 1);
            right_idx = leg_pairs(p, 2);
            
            left_angles_idx = (left_idx - 1) * 3 + 1;
            right_angles_idx = (right_idx - 1) * 3 + 1;
            
            left_angles = angles(left_angles_idx : left_angles_idx + 2);
            right_angles = angles(right_angles_idx : right_angles_idx + 2);
            
            right_angles_mirrored = -right_angles;
            angle_diff = sum(abs(left_angles - right_angles_mirrored));
            symmetry_errors = symmetry_errors + angle_diff;
            
            left_foot = foot_positions(left_idx, :);
            right_foot = foot_positions(right_idx, :);
            right_foot_mirrored = [right_foot(1), -right_foot(2), right_foot(3)];
            foot_diff = norm(left_foot - right_foot_mirrored);
            symmetry_errors = symmetry_errors + foot_diff * 0.5;
        end
        
        f_symmetry = 1 / (1 + symmetry_errors);
        
        % compute stability from support polygon and center of mass
        foot_xy = foot_positions(:, 1:2);
        
        try
            k = convhull(foot_xy(:,1), foot_xy(:,2));
            poly_area = polyarea(foot_xy(k, 1), foot_xy(k, 2));
            f_support = 1 / (1 + 1/max(poly_area, 0.1));
        catch
            foot_spread = max(max(foot_xy) - min(foot_xy));
            f_support = min(foot_spread / 10, 1);
        end
        
        foot_center_x = mean(foot_xy(:, 1));
        foot_center_y = mean(foot_xy(:, 2));
        com_distance = sqrt(foot_center_x^2 + foot_center_y^2);
        f_com = min(com_distance / 5, 1);
        
        f_stability = 0.6 * f_support + 0.4 * f_com;
        
        % compute angle smoothness between adjacent legs
        angle_smoothness = 0;
        adjacent_pairs = [1 2; 2 3; 3 4; 5 6; 6 7; 7 8; 8 1];
        
        for pair_idx = 1:size(adjacent_pairs, 1)
            leg1 = adjacent_pairs(pair_idx, 1);
            leg2 = adjacent_pairs(pair_idx, 2);
            
            idx1 = (leg1 - 1) * 3 + 1;
            idx2 = (leg2 - 1) * 3 + 1;
            
            angles1 = angles(idx1 : idx1 + 2);
            angles2 = angles(idx2 : idx2 + 2);
            
            angle_smoothness = angle_smoothness + sum(abs(angles1 - angles2));
        end
        
        f_smoothness = 1 / (1 + angle_smoothness / 10);
        
        % reward forward stride: 
        % tripod 1 pushes forward, 
        % tripod 2 pushes backward
        % reward lateral spread for stability
        
        % extract foot x positions
        tripod1_foot_x = [foot_positions(1,1), foot_positions(6,1), ...
                          foot_positions(3,1), foot_positions(8,1)];
        tripod2_foot_x = [foot_positions(2,1), foot_positions(7,1), ...
                          foot_positions(4,1), foot_positions(5,1)];
        
        % extract foot y positions (lateral spread)
        tripod1_foot_y = [foot_positions(1,2), foot_positions(6,2), ...
                          foot_positions(3,2), foot_positions(8,2)];
        tripod2_foot_y = [foot_positions(2,2), foot_positions(7,2), ...
                          foot_positions(4,2), foot_positions(5,2)];
        
        % compute mean x and y positions of tripod feet
        tripod1_x_mean = mean(tripod1_foot_x);
        tripod2_x_mean = mean(tripod2_foot_x);
        tripod1_y_mean = mean(tripod1_foot_y);
        tripod2_y_mean = mean(tripod2_foot_y);
        
        % compute forward stride along x-axis and 
        % lateral spread along y-axis
        forward_stride = tripod1_x_mean - tripod2_x_mean;
        
        % reward positive forward stride 
        lateral_spread = abs(tripod1_y_mean - tripod2_y_mean);
        
        % combined forward metric
        if forward_stride > 0
            f_forward_stride = min(forward_stride / 3, 1);  % normalize and cap
        else
            f_forward_stride = 0.1;  % penalty if backwards or aligned
        end
        
        % reward lateral spread along y-axis for stability
        f_lateral_spread = min(lateral_spread / 3, 1);
        
        % combined forward metric
        f_forward = 0.7 * f_forward_stride + 0.3 * f_lateral_spread;
        
        % reward gait coordination: 
        % based on coxa and femur angle synchronization (smoother movement)
        tripod1_coxa = [angles(1), angles(16), angles(7), angles(22)];
        tripod2_coxa = [angles(4), angles(19), angles(10), angles(13)];
        
        tripod1_coxa_var = std(tripod1_coxa);
        tripod2_coxa_var = std(tripod2_coxa);
        
        coxa_coordination = (tripod1_coxa_var + tripod2_coxa_var);
        f_gait = 1 / (1 + coxa_coordination);
        
        % compute composite fitness score from criteria
        w_height = 0.20; % weight for foot height criterion
        w_symmetry = 0.15; % weight for left-right symmetry
        w_stability = 0.15; % weight for stability 
        w_smoothness = 0.10; % weight for angle smoothness
        w_forward = 0.30;  % weight for forward stride (highest)
        w_gait = 0.10;     % weight for gait coordination
        
        % compute fitness score from all
        f = w_height * f_height ...
          + w_symmetry * f_symmetry ...
          + w_stability * f_stability ...
          + w_smoothness * f_smoothness ...
          + w_forward * f_forward ...
          + w_gait * f_gait;
        
        f = max(0, min(1, f));
        
    catch
        f = 0;
    end
end

    % tournament selection
function parent = tournament_select(population, fitness)
    k = 3; % tournament size
    candidates = randi(size(population,1), [1 k]);
    [~, best_idx] = max(fitness(candidates));
    parent = population(candidates(best_idx), :);
end

function [child1, child2] = single_point_crossover(p1, p2)
    % single point crossover
    point = randi(length(p1)-1);
    child1 = [p1(1:point), p2(point+1:end)];
    child2 = [p2(1:point), p1(point+1:end)];
end

function child = mutate_realistic(child, rate)
    % apply small mutations to each joint

    for i = 1:length(child)
        if rand < rate
            child(i) = child(i) + randn * 0.1; 
            
            %Apply per-joint type bounds
            joint_type = mod(i-1, 3) + 1; 
            
            if joint_type == 1  % coxa
                child(i) = min(max(child(i), -pi/6), pi/6);
            elseif joint_type == 2  % femur
                child(i) = min(max(child(i), -pi/3), -pi/6);
            else  % tibia
                child(i) = min(max(child(i), -pi/6), pi/6);
            end
        end
    end
end

% compute positions of leg joints in 3D
function [j1, j2, j3, j4] = forward_leg_kinematics2(base_pos, base_angle, joint_angles, seg_lengths)

    theta1 = joint_angles(1); % coxa
    theta2 = joint_angles(2); % femur
    theta3 = joint_angles(3); % tibia
    l1 = seg_lengths(1);      % coxa length
    l2 = seg_lengths(2);      % femur length
    l3 = seg_lengths(3);      % tibia length

    % base joint position
    j1 = base_pos;

    % horizontal heading after coxa rotation
    heading = base_angle + theta1;

    % coxa joint position
    j2 = j1 + l1 * [cos(heading), sin(heading), 0];

    % femur joint position
    j3 = j2 + l2 * [cos(heading)*cos(theta2), sin(heading)*cos(theta2), sin(theta2)];

    % tibia joint position
    total_elev = theta2 + theta3;
    j4 = j3 + l3 * [cos(heading)*cos(total_elev), sin(heading)*cos(total_elev), sin(total_elev)];
end