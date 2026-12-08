%Allen-Cahn Solver

%define constants
eps = 0.01; a = -2; b = 4; T = 200;
h = 0.01; tau = 0.01;
x = (a:h:b)'; N = length (x);
ga = 0; gb = 0;
utime = zeros(N,T/tau+1);
utimeback = zeros (N,T/tau+1);
t_span = 0:tau:T;

%initial conditions (random noise)
rng(2);
%u = 0.1*rand(N,1)-0.05;
u = 0.5*(1-tanh(x/(2*sqrt(2)*eps)));
%u = zeros (N,1)
uback = u; 
u0_ode = u;

%Create the negative Laplacian
%Laplacian matrix
%Construct the Laplacian matrix using finite difference method
one_vec = ones (N,1);
u(1) = ga; u(end) = gb;
uback = u; u0_ode = u;
lap = spdiags([one_vec, -2*one_vec, one_vec], -1:1, N, N); 
lap(1, 1) = 0; 
lap(N, N) = 0;
A = (eye(N)-tau*eps^2*lap/h^2);

%Forward Euler
for step = 1:(T/tau+1)
    utime(:,step) = u;
    u = u + tau*(eps^2 * (lap*u) /(h^2) + u - u.^3);
end

%Backwards Euler 
for steps = 1:(T/tau+1)
    utimeback(:,steps) = uback;
    uback = A\(uback + tau * (uback-uback.^3));
end

%"Perfect solver"
rhs = @(t, y) eps^2 * (lap * y) / (h^2) + y - y.^3;
[~, y_ode] = ode45(rhs, t_span, u0_ode);
utime_ode = y_ode'; 

%for task 3, you can plot this with the things from below 
%utime is an array of the solutions at given times (forward)
%utimeback is the same for backwards
%the plotting can be done below
%also plot the analytical solution from task 2

idx = 1:150:length(t_span);
t_labels = arrayfun(@(t) sprintf('t = %.2f', t_span(t)), idx, 'UniformOutput', false);

%for task 3, you can plot this with the things from below 
%utime is an array of the solutions at given times (forward)
%utimeback is the same for backwards
%the plotting can be done below
%also plot the analytical solution from task 2

idx = 1:1500:length(t_span)-1500;
t_labels = arrayfun(@(t) sprintf('t = %.2f', t_span(t)), idx, 'UniformOutput', false);

figure
h1 = plot(x, utime(:, idx), '-');
xlabel('x', 'FontSize', 12); ylabel('u(x,t)', 'FontSize', 12);
title('Forward Euler');
legend(h1, t_labels, 'Location', 'best','NumColumns',4);

figure
h2 = plot(x, utimeback(:, idx), '-');
xlabel('x', 'FontSize', 12); ylabel('u(x,t)', 'FontSize', 12);
title('Backward Euler');
legend(h2, t_labels, 'Location', 'best','NumColumns',4);

figure
h3 = plot(x, utime_ode(:, idx), '-');
xlabel('x', 'FontSize', 12); ylabel('u(x,t)', 'FontSize', 12);
title('Allen Cahn with initial conditions of travelling wave');
yval = [-0.4, 1.2];
ylim(yval)
legend(h3, t_labels, 'Location', 'best','NumColumns',4);
