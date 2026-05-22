function plot_spider_pose(angles)
    % plotting Spider Pose 

    % parameters
    n_legs = 8;
    segment_lengths = [1.2, 0.7, 1.0];  
    a = 1.5;  
    b = 1.0;  

    % base leg angles
    left_leg_angles = deg2rad([45, 75, 105, 135]);
    right_leg_angles = deg2rad([-135, -105, -75, -45]);
    base_angles = [left_leg_angles, right_leg_angles];

    % leg labels
    leg_labels = {'L1', 'L2', 'L3', 'L4', 'R4', 'R3', 'R2', 'R1'};

    % validating input
    if numel(angles) ~= n_legs * 3
        error('Input angles must be a 1x24 vector (3 angles per leg for 8 legs).');
    end

    % setup 3D spider pose figure
    figure(1); clf;
    set(gcf, 'Color', 'w');
    axis equal;
    grid on;
    hold on;
    xlabel('x'); ylabel('y'); zlabel('z');
    view(45, 45);
    xlim([-4 4]); ylim([-4 4]); zlim([-2 2]);

    % plot spider body as ellipsoid
    [x, y, z] = ellipsoid(0, 0, 0, a, b, 0.6, 30);
    surf(x, y, z, 'FaceColor', [0.1 0.1 0.1], 'EdgeColor', 'none', 'FaceAlpha', 0.9);

    % render head marker
    plot3(a + 0.2, 0, 0.3, 'r^', 'MarkerSize', 10, 'MarkerFaceColor', 'r');

    fprintf('--- spider pose ---\n');

    % store spider foot positions
    foot_positions = zeros(n_legs, 3);

    % primary spider leg loop
    for i = 1:n_legs
        idx = (i - 1) * 3 + 1;
        theta1 = angles(idx);
        theta2 = angles(idx + 1);
        theta3 = angles(idx + 2);

        fprintf('Leg %s: theta1 = %.3f rad, theta2 = %.3f rad, theta3 = %.3f rad\n', ...
            leg_labels{i}, theta1, theta2, theta3);

        % compute spider leg base coordinates
        angle = base_angles(i);
        x_base = a * cos(angle);
        y_base = b * sin(angle);
        base_pos = [x_base, y_base, 0];

        % render using 3d forward kinematics
        [j1, j2, j3, j4] = forward_leg_kinematics2(base_pos, angle, ...
            [theta1, theta2, theta3], segment_lengths);

        % save spider foot position 
        foot_positions(i,:) = j4;

        % plot leg segments
        plot3([j1(1), j2(1)], [j1(2), j2(2)], [j1(3), j2(3)], 'k-', 'LineWidth', 2);
        plot3([j2(1), j3(1)], [j2(2), j3(2)], [j2(3), j3(3)], 'b-', 'LineWidth', 2);
        plot3([j3(1), j4(1)], [j3(2), j4(2)], [j3(3), j4(3)], 'r-', 'LineWidth', 2);
        plot3(j4(1), j4(2), j4(3), 'ro', 'MarkerSize', 5, 'MarkerFaceColor', 'r');

        % label leg
        offset = 0.2;
        label_pos = base_pos + offset * [cos(angle), sin(angle), 0];
        text(label_pos(1), label_pos(2), label_pos(3)+0.05, leg_labels{i}, ...
            'FontSize', 12, 'FontWeight', 'bold');
    end
    hold off;
end

% spider leg forward kinematics
function [j1, j2, j3, j4] = forward_leg_kinematics2(base_pos, base_angle, joint_angles, segment_lengths)
    theta1 = joint_angles(1); % coxa yaw
    theta2 = joint_angles(2); % femur pitch
    theta3 = joint_angles(3); % tibia pitch
    L1 = segment_lengths(1);  
    L2 = segment_lengths(2);  
    L3 = segment_lengths(3);  

    j1 = base_pos;

    % coxa bend DOWN with axis-angle rotation (legs beneath body)
    coxa_elevation = deg2rad(-2);
    coxa_horiz_dir = [cos(base_angle + theta1), sin(base_angle + theta1), 0];
    rot_axis = cross(coxa_horiz_dir, [0 0 1]);
    R = axis_angle_rotation_matrix(rot_axis, coxa_elevation);
    coxa_dir = (R * coxa_horiz_dir')';
    j2 = j1 + L1 * coxa_dir;

    % femur
    femur_rot_axis = cross(coxa_dir, [0 0 1]); femur_rot_axis = femur_rot_axis/norm(femur_rot_axis);
    femur_dir = rotate_vector(coxa_dir, femur_rot_axis, theta2);
    j3 = j2 + L2 * femur_dir;

    % tibia
    tibia_rot_axis = cross(femur_dir, [0 0 1]); tibia_rot_axis = tibia_rot_axis/norm(tibia_rot_axis);
    tibia_dir = rotate_vector(femur_dir, tibia_rot_axis, theta3);
    j4 = j3 + L3 * tibia_dir;
end

% helper functions
function R = axis_angle_rotation_matrix(axis, angle)
    axis = axis/norm(axis); x=axis(1); y=axis(2); z=axis(3);
    c=cos(angle); s=sin(angle); C=1-c;
    R = [x*x*C+c, x*y*C-z*s, x*z*C+y*s;
         y*x*C+z*s, y*y*C+c, y*z*C-x*s;
         z*x*C-y*s, z*y*C+x*s, z*z*C+c];
end

function v_rot = rotate_vector(v, axis, angle)
    R = axis_angle_rotation_matrix(axis, angle);
    v_rot = (R*v')';
end